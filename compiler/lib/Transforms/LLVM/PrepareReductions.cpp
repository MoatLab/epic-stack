// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "Epic/Passes.h"
#include "Transforms/TensorRewrites.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

namespace mlir {
namespace epic {
#define GEN_PASS_DEF_PREPAREREDUCTIONS
#include "Epic/Passes.h.inc"
}
}

using namespace mlir;
using namespace mlir::epic;

namespace {

bool hasUnitStride(linalg::LinalgOp op, unsigned dim) {
  return llvm::all_of(op->getOpOperands(), [&](OpOperand &operand) {
    AffineMap map = op.getMatchingIndexingMap(&operand);
    if (!map.isFunctionOfDim(dim))
      return true;
    ArrayRef<AffineExpr> indices = map.getResults();
    bool innermostIsDim = indices.back() == getAffineDimExpr(dim, op->getContext());
    bool dimOnlyInnermost =
        llvm::none_of(indices.drop_back(), [&](AffineExpr idx) { return idx.isFunctionOfDim(dim); });
    bool innermostContiguous = cast<MemRefType>(operand.get().getType()).isLastDimUnitStride();
    return innermostIsDim && dimOnlyInnermost && innermostContiguous;
  });
}

void carryAccumulators(RewriterBase &rewriter, linalg::LinalgOp op) {
  SmallVector<Value> outputs(op.getDpsInits());
  for (Value output : outputs)
    if (llvm::count(op->getOperands(), output) != 1)
      return;
  SmallVector<utils::IteratorType> iteratorTypes = op.getIteratorTypesArray();
  rewriter.setInsertionPoint(op);
  linalg::LinalgLoops loops = *linalg::linalgOpToLoops(rewriter, op);
  rewriter.eraseOp(op);

  SmallVector<std::pair<memref::LoadOp, memref::StoreOp>> accumulators;
  Block *body = cast<scf::ForOp>(loops.back()).getBody();
  for (auto apply : llvm::make_early_inc_range(body->getOps<affine::AffineApplyOp>()))
    if (apply.getAffineMap().isIdentity())
      rewriter.replaceOp(apply, apply.getOperands());
  for (auto store : body->getOps<memref::StoreOp>())
    for (auto load : body->getOps<memref::LoadOp>()) {
      bool isAccumulatorPair = llvm::is_contained(outputs, store.getMemRef()) &&
                               load.getMemRef() == store.getMemRef() &&
                               load.getIndices() == store.getIndices();
      if (isAccumulatorPair)
        accumulators.push_back({load, store});
    }
  for (auto [iteratorType, loopOp] : llvm::reverse(llvm::zip_equal(iteratorTypes, loops))) {
    if (!linalg::isReductionIterator(iteratorType))
      return;
    auto loop = cast<scf::ForOp>(loopOp);
    for (auto [load, store] : accumulators) {
      if (!llvm::all_of(load.getIndices(), [&](Value idx) { return loop.isDefinedOutsideOfLoop(idx); }))
        return;
      rewriter.moveOpBefore(load, loop);
      auto yieldStored = [&](OpBuilder &, Location, ArrayRef<BlockArgument>) {
        return SmallVector<Value>{store.getValue()};
      };
      loop = cast<scf::ForOp>(*loop.replaceWithAdditionalYields(
          rewriter, load.getResult(), true, yieldStored));
      rewriter.moveOpAfter(store, loop);
      store.getValueMutable().assign(loop.getResults().back());
    }
  }
}

void shapeReduction(RewriterBase &rewriter, linalg::LinalgOp op) {
  SmallVector<utils::IteratorType> iteratorTypes = op.getIteratorTypesArray();
  if (iteratorTypes.empty() || !linalg::isReductionIterator(iteratorTypes.back()))
    return;
  SmallVector<int64_t> dimSizes = op.getStaticLoopRanges();
  auto order = llvm::to_vector(llvm::seq<unsigned>(0, iteratorTypes.size()));
  auto innermostParallel = llvm::find_if(llvm::reverse(order), [&](unsigned dim) {
    return linalg::isParallelIterator(iteratorTypes[dim]) && dimSizes[dim] != 1 && hasUnitStride(op, dim);
  });
  if (innermostParallel == order.rend())
    return carryAccumulators(rewriter, op);
  unsigned dim = *innermostParallel;
  std::rotate(order.begin() + dim, order.begin() + dim + 1, order.end());
  linalg::GenericOp generic = generalize(rewriter, op);
  linalg::interchangeGenericOp(rewriter, generic, order).value();
}

struct PrepareReductionsPass : public epic::impl::PrepareReductionsBase<PrepareReductionsPass> {
  void runOnOperation() override {
    IRRewriter rewriter(&getContext());
    getOperation().walk([&](linalg::LinalgOp op) { shapeReduction(rewriter, op); });
  }
};

}
