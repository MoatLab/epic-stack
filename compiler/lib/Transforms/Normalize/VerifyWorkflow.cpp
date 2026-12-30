// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "Analysis/ComputeOps.h"
#include "Analysis/DefUse.h"
#include "Analysis/SizeAnalysis.h"
#include "Analysis/WorkflowGraph.h"

#include "Epic/EpicDialect.h"
#include "Epic/EpicOps.h"
#include "Epic/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir {
namespace epic {
#define GEN_PASS_DEF_VERIFYWORKFLOW
#include "Epic/Passes.h.inc"
}
}

using namespace mlir;
using namespace mlir::epic;

namespace {

LogicalResult checkResultDimSizesDeclared(Operation *op) {
  if (isa<RegionBranchOpInterface>(op))
    return success();
  for (OpResult result : op->getResults()) {
    auto shaped = dyn_cast<ShapedType>(result.getType());
    if (!shaped)
      continue;
    for (int64_t dim = 0; dim < shaped.getRank(); ++dim)
      if (shaped.isDynamicDim(dim) && failed(DimSizeBounds({result, dim}, isNamedParam).upperBound()))
        return op->emitError("result #")
               << result.getResultNumber() << " dimension " << dim << " of type " << shaped
               << " has no dimension size stated over named values: no "
                  "equality and no upper bound over `epic.param` arguments and "
                  "literals";
  }
  return success();
}

using Variable = ValueBoundsConstraintSet::Variable;
using Cmp = ValueBoundsConstraintSet::ComparisonOperator;

std::string formText(Attribute form) {
  if (!form)
    return "?";
  std::string text;
  llvm::raw_string_ostream os(text);
  if (auto literal = dyn_cast<IntegerAttr>(form))
    os << literal.getInt();
  else
    os << form;
  return text;
}

std::string dimSizeText(Value value, int64_t dim) { return formText(dimSizeExpr(value, dim)); }

std::string operandDimText(OpOperand &operand, int64_t dim) {
  return ("dimension " + Twine(dim) + " of operand #" +
          Twine(operand.getOperandNumber()) + " (dimension size " +
          dimSizeText(operand.get(), dim) + ")")
      .str();
}

LogicalResult checkProvenEqual(Operation *op, const Variable &lhs,
                               const Variable &rhs, function_ref<std::string()> requirement) {
  if (ValueBoundsConstraintSet::compare(lhs, Cmp::EQ, rhs))
    return success();
  return op->emitError() << op->getName() << " requires that " << requirement()
                         << ", which the compiler does not prove";
}

LogicalResult checkSameDimSizes(Operation *op, Value assigned, Value old) {
  auto type = dyn_cast<RankedTensorType>(assigned.getType());
  for (int64_t dim = 0; type && dim < type.getRank(); ++dim) {
    auto requirement = [&] {
      return ("the value assigned, of dimension size " + dimSizeText(assigned, dim) + " in dimension " +
              Twine(dim) + ", keeps dimension size " + dimSizeText(old, dim))
          .str();
    };
    if (failed(checkProvenEqual(op, dimSizeOf(assigned, dim), dimSizeOf(old, dim), requirement)))
      return failure();
  }
  return success();
}

LogicalResult insertShapeAssert(Operation *before, Value value, int64_t dim, arith::CmpIPredicate predicate,
                                OpFoldResult bound, const std::string &relation) {
  DominanceInfo dominance;
  Rematerialization remat;
  auto available = [&](Value operand, std::optional<int64_t> axis) {
    return !axis && remat.canClone(operand) && dominance.dominates(operand, before);
  };
  auto dimSize = DimSizeBounds(dimSizeOf(value, dim), available).exact();
  if (failed(dimSize))
    return failure();
  OpBuilder builder(before);
  Location loc = before->getLoc();
  Value lhs = getValueOrCreateConstantIndexOp(builder, loc, dimSize->materialize(builder, loc));
  Value rhs = getValueOrCreateConstantIndexOp(builder, loc, bound);
  Value comparison = arith::CmpIOp::create(builder, loc, predicate, lhs, rhs);
  std::string msg = relation + ", over the dimension sizes " + paramNamesOf(comparison);
  cf::AssertOp::create(builder, loc, comparison, msg);
  if (isa<func::FuncOp>(before->getParentOp()))
    before->emitRemark() << "the entry task checks that " << msg;
  return success();
}

LogicalResult checkWindows(OffsetSizeAndStrideOpInterface slice, OpOperand &base,
                           const llvm::SmallBitVector &dropped, Value stored = {}) {
  OpBuilder builder(slice);
  int64_t sourceDim = 0;
  for (auto [dim, offset, size] : llvm::enumerate(slice.getMixedOffsets(), slice.getMixedSizes())) {
    if (dropped.test(dim)) {
      if (!stored)
        continue;
      auto index = dyn_cast<Value>(offset);
      if (index && !entryArgOf(skipIndexCasts(index)) && !getConstantIntValue(offset))
        continue;
      if (ValueBoundsConstraintSet::compare(Variable(offset), Cmp::LT, dimSizeOf(base.get(), dim)))
        continue;
      auto relation = "the index lies within " + operandDimText(base, dim);
      if (failed(insertShapeAssert(slice, base.get(), dim, arith::CmpIPredicate::ugt, offset, relation)))
        return slice->emitError() << "cannot check that " << relation;
      continue;
    }
    if (stored) {
      auto requirement = [&] {
        return ("the stored tensor's dimension size " + dimSizeText(stored, sourceDim) +
                " in dimension " + Twine(sourceDim) + " matches the window size")
            .str();
      };
      if (failed(checkProvenEqual(slice, dimSizeOf(stored, sourceDim), Variable(size), requirement)))
        return failure();
      ++sourceDim;
    }
    // The frontend clamps computed prefix lengths and window offsets.
    auto length = dyn_cast<Value>(size);
    if (length && !isa<BlockArgument>(length))
      continue;
    if (auto index = dyn_cast<Value>(offset); index && !isa<BlockArgument>(index) && !getConstantIntValue(offset))
      offset = builder.getIndexAttr(0);
    auto end = builder.getAffineDimExpr(0) + builder.getAffineDimExpr(1);
    Variable required(AffineMap::get(2, 0, end), ArrayRef{Variable(size), Variable(offset)});
    if (ValueBoundsConstraintSet::compare(required, Cmp::LE, dimSizeOf(base.get(), dim)))
      continue;
    auto atEntry = [](Value value, std::optional<int64_t> axis) {
      return !axis && value.getType().isIndex() && entryArgOf(value);
    };
    auto bound = DimSizeBounds(required, atEntry).upperBound();
    if (failed(bound))
      return slice->emitError("cannot bound the window at entry");
    OpFoldResult sliceEnd = bound->materialize(builder, slice->getLoc());
    std::string relation = "the window";
    if (auto end = getConstantIntValue(sliceEnd))
      relation += " ending at " + std::to_string(*end);
    else if (auto start = getConstantIntValue(offset); start && length && entryArgOf(length)) {
      relation += " ending at " + formText(paramName(length));
      if (*start)
        relation += " + " + std::to_string(*start);
    }
    relation += " lies within " + operandDimText(base, dim);
    if (failed(insertShapeAssert(slice, base.get(), dim, arith::CmpIPredicate::sge, sliceEnd, relation)))
      return slice->emitError() << slice->getName() << " requires that " << relation
                          << ", which the compiler does not prove, and the run computes "
                             "that dimension size after the first task";
  }
  return success();
}

LogicalResult requireEqual(OpOperand &a, int64_t dimA, OpOperand &b, int64_t dimB) {
  return checkProvenEqual(a.getOwner(), dimSizeOf(a.get(), dimA), dimSizeOf(b.get(), dimB),
                          [&] { return operandDimText(a, dimA) + " equals " + operandDimText(b, dimB); });
}

LogicalResult checkLinalgShapes(linalg::LinalgOp linalgOp) {
  SmallVector<std::pair<OpOperand *, int64_t>> firstUse(linalgOp.getNumLoops());
  for (OpOperand &operand : linalgOp->getOpOperands()) {
    if (!isa<ShapedType>(operand.get().getType()))
      continue;
    for (auto [dim, expr] : llvm::enumerate(linalgOp.getMatchingIndexingMap(&operand).getResults()))
      if (auto loop = dyn_cast<AffineDimExpr>(expr)) {
        auto &[first, firstDim] = firstUse[loop.getPosition()];
        if (!first) {
          first = &operand;
          firstDim = dim;
        } else if (failed(requireEqual(operand, dim, *first, firstDim)))
          return failure();
      }
  }
  return success();
}

LogicalResult checkShapes(Operation *op) {
  if (auto linalgOp = dyn_cast<linalg::LinalgOp>(op))
    return checkLinalgShapes(linalgOp);
  if (isa<CompactOp>(op)) {
    auto operands = op->getOpOperands();
    for (OpOperand &other : operands.drop_front()) {
      auto type = dyn_cast<ShapedType>(other.get().getType());
      for (int64_t dim = 0; type && dim < type.getRank(); ++dim)
        if (failed(requireEqual(operands.front(), dim, other, dim)))
          return failure();
    }
    return success();
  }
  if (auto insert = dyn_cast<tensor::InsertSliceOp>(op))
    return checkWindows(insert, insert.getDestMutable(), insert.getDroppedDims(), insert.getSource());
  if (auto extract = dyn_cast<tensor::ExtractSliceOp>(op))
    return checkWindows(extract, extract.getSourceMutable(), extract.getDroppedDims());
  if (auto loop = dyn_cast<scf::ForOp>(op)) {
    for (auto [next, init] : llvm::zip(loop.getYieldedValues(), loop.getInitArgs()))
      if (failed(checkSameDimSizes(op, next, init)))
        return failure();
  }
  if (auto stream = dyn_cast<StreamOp>(op); stream && !stream.isBufferForm()) {
    for (OpOperand &init : stream.getIterInitsMutable())
      if (failed(checkSameDimSizes(op, stream.tieOf(init).yielded()->get(), init.get())))
        return failure();
  }
  if (auto conditional = dyn_cast<scf::IfOp>(op); conditional && conditional.elseBlock()) {
    for (auto [then, other] :
         llvm::zip(conditional.thenYield().getOperands(), conditional.elseYield().getOperands()))
      if (failed(checkSameDimSizes(op, then, other)))
        return failure();
  }
  return success();
}

LogicalResult checkDeclaredDimSize(func::FuncOp fn, OpOperand &output, int64_t dim,
                                   Attribute declared, Attribute actual) {
  Operation *returnOp = output.getOwner();
  std::string relation = ("result " + Twine(output.getOperandNumber()) + " dimension " + Twine(dim) +
                          " is declared with dimension size " + formText(declared))
                             .str();
  OpFoldResult size;
  if (auto literal = dyn_cast<IntegerAttr>(declared)) {
    size = Builder(fn.getContext()).getIndexAttr(literal.getInt());
  } else if (BlockArgument arg = argNamed(fn, declared)) {
    size = Value(arg);
  } else {
    returnOp->emitRemark() << relation << ", which no parameter carries; not checked";
    return success();
  }

  auto equal = ValueBoundsConstraintSet::strongCompare(dimSizeOf(output.get(), dim), Cmp::EQ, Variable(size));
  if (succeeded(equal) && *equal)
    return success();
  if (succeeded(equal))
    return returnOp->emitError() << relation << ", and the value returned has dimension size "
                                 << formText(actual);
  if (failed(insertShapeAssert(returnOp, output.get(), dim, arith::CmpIPredicate::eq, size, relation)))
    returnOp->emitRemark() << relation << "; not checked, since the run computes the "
                                          "returned dimension size after the first task";
  return success();
}

LogicalResult checkResultShape(func::FuncOp fn, OpOperand &output) {
  unsigned idx = output.getOperandNumber();
  Value result = output.get();
  if (BlockArgument mutated = argWrittenByResult(fn, idx))
    return checkSameDimSizes(output.getOwner(), result, mutated);
  auto type = dyn_cast<RankedTensorType>(result.getType());
  auto declared = fn.getResultAttrOfType<ArrayAttr>(idx, annot::kDimExpr);
  bool callerAllocates = !fn.getResultAttr(idx, annot::kResultIsHandle);
  if (!type || (!declared && !callerAllocates))
    return success();
  for (int64_t dim = 0; dim < type.getRank(); ++dim) {
    Attribute actual = dimSizeExpr(result, dim);
    if (declared && actual != declared[dim] &&
        failed(checkDeclaredDimSize(fn, output, dim, declared[dim], actual)))
      return failure();
    if (callerAllocates && type.isDynamicDim(dim) && !isa_and_nonnull<StringAttr>(actual))
      return output.getOwner()->emitError("result ")
             << idx << " dimension " << dim << " has size " << formText(actual)
             << ", and the compiler sizes a result the caller allocates by named dimension sizes only";
  }
  return success();
}

SmallVector<StringRef> dimensionParams(Value value, int64_t dim, const Profile &profile, bool unboundOnly) {
  SmallVector<StringRef> names;
  FailureOr<ReifiedDimSize> exact = DimSizeBounds(dimSizeOf(value, dim), isNamedParam).exact();
  if (failed(exact))
    return names;
  for (Value leaf : llvm::make_first_range(exact->operands))
    if (StringAttr name = paramName(leaf); name && !(unboundOnly && profile.sizes.count(name.getValue().str())))
      names.push_back(name.getValue());
  return names;
}

LogicalResult checkPositiveExtents(Value value, SizeResolver &sizes, const Profile &profile,
                                   function_ref<InFlightDiagnostic()> emitError) {
  auto type = cast<ShapedType>(value.getType());
  for (int64_t dim = 0; dim < type.getRank(); ++dim) {
    std::optional<SizeValue> size = sizes.of(value, dim);
    if (size && size->value > 0)
      continue;
    InFlightDiagnostic error = emitError();
    error << " of type " << type << ", whose dimension " << dim;
    SmallVector<StringRef> names = dimensionParams(value, dim, profile, !size);
    auto printNames = [&] {
      llvm::interleave(names, [&](StringRef name) { error << "'" << name << "'"; }, [&] { error << ", "; });
    };
    if (size) {
      error << " has size 0";
      if (!names.empty()) {
        error << " under cost model profile '" << profile.path << "' through the binding of ";
        printNames();
      }
      return error << "; a dimension size must be positive";
    }
    error << " has no size under cost model profile '" << profile.path << "'";
    if (names.empty())
      return error;
    error << (names.size() == 1 ? "; no binding " : "; no bindings ");
    printNames();
    return error;
  }
  return success();
}

LogicalResult checkTileExtents(func::FuncOp funcOp, const Profile &profile) {
  SizeResolver sizes(profile, TileBound::whole);
  DenseSet<Value> checked;
  auto check = [&](Value value, function_ref<InFlightDiagnostic()> report) {
    if (!isa<ShapedType>(value.getType()) || !checked.insert(value).second)
      return success();
    return checkPositiveExtents(value, sizes, profile, report);
  };
  for (BlockArgument arg : funcOp.getArguments()) {
    auto reportArg = [&] {
      return funcOp.emitError("entry point '")
             << funcOp.getSymName() << "' reads flash argument #"
             << arg.getArgNumber();
    };
    if (inFlash(arg) && failed(check(arg, reportArg)))
      return failure();
  }
  WalkResult walk = funcOp.walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (isa<TieDimsOp>(op))
      return WalkResult::advance();
    bool compute = isComputeOp(op);
    unsigned numInputs = compute ? op->getNumOperands() : 0;
    if (auto stream = dyn_cast<StreamOp>(op))
      numInputs = 1 + stream.getWindows().size();
    for (auto [i, input] : llvm::enumerate(op->getOperands().take_front(numInputs)))
      if (failed(check(input, [&] { return op->emitError("operand #") << i; })))
        return WalkResult::interrupt();
    for (OpResult result : op->getResults()) {
      if (!compute && !inFlash(result))
        continue;
      if (failed(check(result, [&] { return op->emitError("result #") << result.getResultNumber(); })))
        return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return failure(walk.wasInterrupted());
}

LogicalResult checkFunction(func::FuncOp funcOp, const Profile &profile) {
  WalkResult walk = funcOp.walk([&](Operation *op) {
    if (isGraphNode(op) && failed(checkResultDimSizesDeclared(op)))
      return WalkResult::interrupt();
    if (failed(checkShapes(op)))
      return WalkResult::interrupt();
    return WalkResult::advance();
  });
  if (walk.wasInterrupted())
    return failure();
  for (OpOperand &output : funcOp.front().getTerminator()->getOpOperands())
    if (failed(checkResultShape(funcOp, output)))
      return failure();
  return checkTileExtents(funcOp, profile);
}

struct VerifyWorkflowPass : public epic::impl::VerifyWorkflowBase<VerifyWorkflowPass> {
  void runOnOperation() override {
    const Profile &profile = lookupProfile(&getContext());
    auto verify = [&](func::FuncOp func) { return checkFunction(func, profile); };
    if (failed(forEachWorkflow(getOperation(), verify)))
      signalPassFailure();
  }
};

}
