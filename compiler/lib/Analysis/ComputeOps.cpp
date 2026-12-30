// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "ComputeOps.h"

#include "WorkflowGraph.h"

#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Linalg/Utils/Utils.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace mlir::epic;

Value mlir::epic::fillValueOf(Operation *op) {
  if (auto fill = dyn_cast<linalg::FillOp>(op))
    return fill.getDpsInputs()[0];
  if (auto generic = dyn_cast<linalg::GenericOp>(op))
    return linalg::isaFillOpInterface(generic).value_or(Value());
  return {};
}

bool mlir::epic::mapsElementsInOrder(linalg::LinalgOp op) {
  return linalg::isElementwise(op) && llvm::all_of(op->getOpOperands(), [&](OpOperand &operand) {
    return op.isScalar(&operand) || op.getMatchingIndexingMap(&operand).isIdentity();
  });
}

bool mlir::epic::isComputeOp(Operation *op) {
  return isa<linalg::LinalgOp, GatherOp, CallExternalOp, CompactOp, MergeSparseOp>(op);
}

bool mlir::epic::isDenseOp(Operation *op) {
  auto linalgOp = dyn_cast<linalg::LinalgOp>(op);
  return linalgOp && (op->hasAttr(annot::kDenseOps) || linalg::isaContractionOpInterface(linalgOp) ||
                      linalg::isaConvolutionOpInterface(linalgOp));
}

bool mlir::epic::isScalarCompute(Operation *op) {
  if (isa<memref::LoadOp, memref::StoreOp>(op))
    return true;
  StringRef dialect = op->getName().getDialectNamespace();
  return (dialect == "arith" || dialect == "math" || dialect == "affine") &&
         !op->getNumRegions() && !isa<arith::ConstantOp>(op) &&
         !llvm::all_of(op->getResultTypes(), [](Type type) { return isa<IndexType>(type); });
}

SmallVector<Type, 4> mlir::epic::arithmeticTypes(Operation *op) {
  SmallVector<Type, 4> types;
  auto collect = [&](TypeRange values) {
    for (Type type : values) {
      Type elem = getElementTypeOrSelf(type);
      if (elem.isIntOrFloat() && !llvm::is_contained(types, elem))
        types.push_back(elem);
    }
  };
  if (!isa<scf::IfOp>(op))
    collect(op->getOperandTypes());
  collect(op->getResultTypes());
  if (!hasIndependentlyScheduledRegions(op))
    for (Region &region : op->getRegions())
      region.walk([&](Operation *nested) {
        collect(nested->getOperandTypes());
        collect(nested->getResultTypes());
      });
  return types;
}

Bytes mlir::epic::widestElementBytes(Operation *op) {
  Bytes width = 1;
  for (Type type : arithmeticTypes(op))
    width = std::max(width, elemByteWidth(type));
  return width;
}

int64_t mlir::epic::flopsPerPoint(Block &payload) {
  return llvm::count_if(payload.without_terminator(), [](Operation &op) { return isScalarCompute(&op); });
}

static std::optional<CombineKind> combineKindOf(Operation *combine) {
  return TypeSwitch<Operation *, std::optional<CombineKind>>(combine)
      .Case([](arith::AddIOp) { return CombineKind::addi; })
      .Case([](arith::MulIOp) { return CombineKind::muli; })
      .Case([](arith::AndIOp) { return CombineKind::andi; })
      .Case([](arith::OrIOp) { return CombineKind::ori; })
      .Case([](arith::MaxSIOp) { return CombineKind::maxs; })
      .Case([](arith::MinSIOp) { return CombineKind::mins; })
      .Case([](arith::MaxUIOp) { return CombineKind::maxu; })
      .Case([](arith::MinUIOp) { return CombineKind::minu; })
      .Case([](arith::AddFOp) { return CombineKind::addf; })
      .Case([](arith::MulFOp) { return CombineKind::mulf; })
      .Case([](arith::MaximumFOp) { return CombineKind::maximumf; })
      .Case([](arith::MinimumFOp) { return CombineKind::minimumf; })
      .Default([](Operation *) { return std::nullopt; });
}

std::optional<CombineKind> mlir::epic::reductionKind(linalg::LinalgOp op, OpOperand *init) {
  auto accumulators = op.getBlock()->getArguments().drop_front(op.getNumDpsInputs());
  unsigned index = op.getMatchingYieldValue(init)->getOperandNumber();
  SmallVector<Operation *> ops;
  if (!matchReduction(accumulators, index, ops) || ops.size() != 1)
    return std::nullopt;
  return combineKindOf(ops.front());
}

std::optional<CombineKind> mlir::epic::reductionKind(linalg::ReduceOp reduce) {
  Block &body = reduce.getCombiner().front();
  if (reduce.getInputs().size() != 1 || reduce.getInits().size() != 1 ||
      !llvm::hasSingleElement(body.without_terminator()) || !body.getArgument(0).hasOneUse())
    return std::nullopt;
  return reductionKind(reduce, reduce.getDpsInitOperand(0));
}

std::optional<CombineKind> mlir::epic::reductionKind(const StreamTie &tie) {
  Value carried = tie.arg(), yielded = tie.yielded()->get();
  if (!carried.hasOneUse() || !yielded.hasOneUse())
    return std::nullopt;
  OpOperand &use = *carried.use_begin();
  auto op = dyn_cast<linalg::LinalgOp>(use.getOwner());
  if (!op)
    return use.getOwner() == yielded.getDefiningOp() ? combineKindOf(use.getOwner()) : std::nullopt;
  if (op.isAllParallelLoops() || !op.isDpsInit(&use) || op.getTiedOpResult(&use) != yielded ||
      !op.getMatchingIndexingMap(&use).isProjectedPermutation())
    return std::nullopt;
  return reductionKind(op, &use);
}
