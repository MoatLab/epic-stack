// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "Analysis/DefUse.h"
#include "Analysis/UnitEligibility.h"
#include "Analysis/WorkflowGraph.h"

#include "Epic/EpicDialect.h"
#include "Epic/Passes.h"
#include "Epic/CsdModel.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/Transforms/Transforms.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/CastInterfaces.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir {
namespace epic {
#define GEN_PASS_DEF_NORMALIZEWORKFLOW
#include "Epic/Passes.h.inc"
}
}

using namespace mlir;
using namespace mlir::epic;

namespace {

bool isCast(Operation *op) {
  bool isArithCast = isa<CastOpInterface>(op) && isa<arith::ArithDialect>(op->getDialect());
  if (isArithCast)
    return true;

  auto mapOp = dyn_cast<linalg::MapOp>(op);
  if (!mapOp || !llvm::hasSingleElement(mapOp.getBlock()->without_terminator()))
    return false;
  return isCast(&mapOp.getBlock()->front());
}

void hoistCastsAndIntegerOps(Operation *op) {
  if (op->getNumResults() != 1 || !isGraphNode(op))
    return;
  // Expose invariant indices to CSE without speculating tensor reads.
  if (op->getResult(0).getType().isIntOrIndex() && op->getNumRegions() == 0 && isPure(op) &&
      llvm::all_of(op->getOperandTypes(), [](Type type) { return type.isIntOrIndex(); })) {
    if (Operation *loop = outermostInvariantLoop(op, op->getOperands()))
      op->moveBefore(loop);
  }

  if (!isCast(op))
    return;
  Block *block = op->getBlock();
  if (Operation *last = lastDefInBlock(op->getOperands(), block))
    op->moveAfter(last);
  else if (op != &block->front())
    op->moveBefore(block, block->begin());
}

LogicalResult computeInIndex(arith::IndexCastOp castOp, PatternRewriter &rewriter) {
  Operation *def = castOp.getIn().getDefiningOp();
  bool isIndexCastOfArith = castOp.getIn().getType().isInteger(64) &&
                            isa_and_nonnull<arith::AddIOp, arith::SubIOp, arith::MulIOp>(def);
  if (!isIndexCastOfArith)
    return failure();
  SmallVector<Value> operands;
  for (Value operand : def->getOperands()) {
    rewriter.setInsertionPointAfterValue(operand);
    operands.push_back(rewriter.createOrFold<arith::IndexCastOp>(def->getLoc(), castOp.getType(), operand));
  }
  rewriter.setInsertionPoint(castOp);
  rewriter.replaceOp(
      castOp, rewriter.create(def->getLoc(), def->getName().getIdentifier(), operands, castOp.getType()));
  if (def->use_empty())
    rewriter.eraseOp(def);
  return success();
}

void placeResidentArgsInSlm(func::FuncOp funcOp, const CsdModel &model) {
  if (unitHolding(DataLocation::npu, model))
    return;
  retypeInSlm(funcOp, [](Value value) { return getValueLocation(value) == DataLocation::npu; });
  funcOp.setFunctionType(
      FunctionType::get(funcOp.getContext(), funcOp.front().getArgumentTypes(), funcOp.getResultTypes()));
}

template <typename Product>
LogicalResult foldInputTranspose(Product op, PatternRewriter &rewriter) {
  constexpr bool matmul = std::is_same_v<Product, linalg::MatmulOp>;
  if constexpr (matmul)
    if (op.hasUserDefinedMaps())
      return failure();
  SmallVector<Value, 2> inputs(op.getInputs());
  for (unsigned side : {1u, 0u}) {
    auto transpose = inputs[side].getDefiningOp<linalg::TransposeOp>();
    if (!transpose || !inputs[side].hasOneUse() || transpose->getBlock() != op->getBlock() ||
        transpose.getPermutation() != ArrayRef<int64_t>{1, 0})
      continue;
    inputs[side] = transpose.getInput();
    Operation *replacement;
    if constexpr (matmul) {
      SmallVector<NamedAttribute, 1> attrs;
      if (auto cast = op.getCastAttr())
        attrs.push_back(rewriter.getNamedAttr(op.getCastAttrName(), cast));
      if (side == 1)
        replacement = linalg::MatmulTransposeBOp::create(
            rewriter, op.getLoc(), op.getResultTypes(), inputs, op.getDpsInits(), attrs);
      else
        replacement = linalg::MatmulTransposeAOp::create(
            rewriter, op.getLoc(), op.getResultTypes(), inputs, op.getDpsInits(), attrs);
    } else {
      std::swap(inputs[0], inputs[1]);
      replacement = linalg::MatvecOp::create(
          rewriter, op.getLoc(), op.getResultTypes(), inputs, op.getDpsInits());
    }
    copyEpicAttributes(op, replacement);
    rewriter.replaceOp(op, replacement->getResults());
    rewriter.eraseOp(transpose);
    return success();
  }
  return failure();
}

LogicalResult fillSplat(arith::ConstantOp op, PatternRewriter &rewriter) {
  auto type = dyn_cast<RankedTensorType>(op.getType());
  auto splat = dyn_cast<SplatElementsAttr>(op.getValue());
  if (!type || !splat)
    return failure();
  Location loc = op.getLoc();
  Value value = arith::ConstantOp::create(rewriter, loc, splat.getSplatValue<TypedAttr>());
  Value init = tensor::EmptyOp::create(
      rewriter, loc, type.getShape(), type.getElementType(), type.getEncoding());
  rewriter.replaceOpWithNewOp<linalg::FillOp>(op, value, init);
  return success();
}

LogicalResult normalizeCopy(linalg::CopyOp op, PatternRewriter &rewriter) {
  Value input = op.getInputs().front(), output = op.getOutputs().front();
  if (getElementTypeOrSelf(input) != getElementTypeOrSelf(output))
    return linalg::generalizeNamedOp(rewriter, op);
  if (input.getType() != output.getType() || !output.getDefiningOp<tensor::EmptyOp>() ||
      !input.getDefiningOp<linalg::LinalgOp>() || !input.hasOneUse() || !op->hasOneUse())
    return failure();
  rewriter.replaceOp(op, input);
  return success();
}

LogicalResult normalizeCopiesAndTransposes(func::FuncOp func, const GreedyRewriteConfig &config) {
  SmallVector<Operation *> copiesAndDims;
  func.walk([&](Operation *op) {
    auto dim = dyn_cast<tensor::DimOp>(op);
    if (isa<linalg::CopyOp>(op) || (dim && dim.getSource().getDefiningOp<linalg::TransposeOp>()))
      copiesAndDims.push_back(op);
  });
  RewritePatternSet inputs(func.getContext());
  inputs.add(normalizeCopy);
  tensor::DimOp::getCanonicalizationPatterns(inputs, func.getContext());
  if (failed(applyOpPatternsGreedily(copiesAndDims, std::move(inputs), config)))
    return failure();

  SmallVector<linalg::TransposeOp> transposes;
  func.walk([&](linalg::TransposeOp op) {
    if (!op.hasPureTensorSemantics())
      return;
    if (auto previous = op.getInput().getDefiningOp<linalg::TransposeOp>()) {
      op.setPermutation(applyPermutation(previous.getPermutation(), op.getPermutation()));
      op.getInputMutable().set(previous.getInput());
    }
    transposes.push_back(op);
  });

  // Compose the whole chain before materializing a change of location.
  for (auto op : llvm::reverse(transposes)) {
    IRRewriter rewriter(op);
    if (op->use_empty()) {
      rewriter.eraseOp(op);
      continue;
    }
    if (!isIdentityPermutation(op.getPermutation()))
      continue;
    if (op.getInput().getType() == op.getInit().getType())
      rewriter.replaceOp(op, op.getInput());
    else
      rewriter.replaceOpWithNewOp<linalg::CopyOp>(op, op.getInput(), op.getInit());
  }
  return success();
}

LogicalResult normalizeComputations(func::FuncOp funcOp, const GreedyRewriteConfig &config) {
  SmallVector<Operation *> targets;
  funcOp.walk([&](Operation *op) {
    if (isa<linalg::MatmulOp, linalg::VecmatOp, arith::IndexCastOp>(op) ||
        (isa<arith::ArithDialect>(op->getDialect()) &&
         llvm::any_of(op->getResultTypes(), [](Type t) { return isa<RankedTensorType>(t); })))
      targets.push_back(op);
  });

  MLIRContext *ctx = funcOp.getContext();
  RewritePatternSet patterns(ctx);
  patterns.add(foldInputTranspose<linalg::MatmulOp>).add(foldInputTranspose<linalg::VecmatOp>);
  patterns.add(computeInIndex).add(fillSplat);
  arith::IndexCastOp::getCanonicalizationPatterns(patterns, ctx);
  linalg::populateElementwiseToLinalgConversionPatterns(patterns);
  if (failed(applyOpPatternsGreedily(targets, std::move(patterns), config)))
    return failure();
  SmallVector<Operation *> windows;
  funcOp.walk([&](Operation *op) {
    if (isa<affine::AffineMinOp, affine::AffineMaxOp>(op))
      windows.push_back(op);
  });
  IRRewriter rewriter(ctx);
  if (failed(affine::simplifyAffineMinMaxOps(rewriter, windows)))
    return failure();
  funcOp.walk(hoistCastsAndIntegerOps);
  return success();
}

struct NormalizeWorkflowPass : public epic::impl::NormalizeWorkflowBase<NormalizeWorkflowPass> {
  void runOnOperation() override {
    const CsdModel &model = csdModel(&getContext());
    for (auto decl : getOperation().getOps<ExternOp>())
      if (failed(checkTargets(decl, model)))
        return signalPassFailure();
    GreedyRewriteConfig config;
    config.setStrictness(GreedyRewriteStrictness::ExistingAndNewOps);
    auto normalize = [&](func::FuncOp func) {
      placeResidentArgsInSlm(func, model);
      if (failed(normalizeCopiesAndTransposes(func, config)) || failed(normalizeComputations(func, config)))
        return failure();
      return checkUnitEligibility(func, model);
    };
    if (failed(forEachWorkflow(getOperation(), normalize)))
      signalPassFailure();
  }
};

}
