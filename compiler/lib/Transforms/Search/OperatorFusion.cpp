// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "OperatorFusion.h"

#include "Analysis/ComputeOps.h"
#include "Analysis/DefUse.h"
#include "Analysis/WorkflowGraph.h"
#include "Transforms/TensorRewrites.h"

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"

using namespace mlir;
using namespace mlir::epic;

namespace {

bool haveCommonUnit(Operation *producer, Operation *consumer, const UnitEligibility &analysis) {
  const auto &producers = analysis[producer];
  return llvm::any_of(analysis[consumer], [&](ComputeUnit unit) {
    return llvm::is_contained(producers, unit);
  });
}

bool hasOtherReaders(OpOperand *operand) {
  return llvm::any_of(operand->get().getUsers(), [&](Operation *user) { return user != operand->getOwner(); });
}

bool consumerIsFirstReader(OpOperand *fusedOperand) {
  DominanceInfo dominance;
  Operation *consumer = fusedOperand->getOwner();
  return llvm::all_of(fusedOperand->get().getUsers(), [&](Operation *user) {
    return user == consumer || dominance.properlyDominates(consumer, user, false);
  });
}

bool isRereadableArg(BlockArgument arg) {
  return entryFuncOf(arg) && !isDeclaredMutable(arg);
}

bool readsOnly(linalg::LinalgOp op, function_ref<bool(Value)> accepts) {
  return llvm::all_of(op->getOpOperands(), [&](OpOperand &operand) {
    return !op.payloadUsesValueFromOperand(&operand) || accepts(operand.get());
  });
}

bool canReadAgain(Value value) {
  auto arg = dyn_cast<BlockArgument>(viewRoot(value));
  return !arg || !isa<RankedTensorType>(value.getType()) || isRereadableArg(arg);
}

void addFusionSites(linalg::LinalgOp consumer, const UnitEligibility &analysis, FusionSites &sites) {
  if (!consumer.hasPureTensorSemantics())
    return;
  for (OpOperand *operand : consumer.getDpsInputOperands()) {
    auto producer = operand->get().getDefiningOp<linalg::LinalgOp>();
    if (!producer || !producer.isAllParallelLoops() || producer->getNumResults() != 1 ||
        !isa<RankedTensorType>(operand->get().getType()) || !haveCommonUnit(producer, consumer, analysis))
      continue;

    NodePair pair{*lastNodeNumber(producer), *lastNodeNumber(consumer)};
    if (consumerIsFirstReader(operand))
      sites.try_emplace(FusionEdge{pair, false}, operand);
    if (hasOtherReaders(operand) && readsOnly(producer, canReadAgain))
      sites.try_emplace(FusionEdge{pair, true}, operand);
  }
}

OpOperand *firstOperandFrom(linalg::GenericOp consumer, Operation *producer) {
  for (OpOperand *input : consumer.getDpsInputOperands())
    if (input->get().getDefiningOp() == producer)
      return input;
  return nullptr;
}

bool hasRereadableRoots(Value value) {
  value = viewRoot(value);
  if (auto arg = dyn_cast<BlockArgument>(value))
    return isRereadableArg(arg);
  Operation *op = value.getDefiningOp();
  if (op->hasTrait<OpTrait::ConstantLike>())
    return true;
  auto producer = dyn_cast<linalg::LinalgOp>(op);
  return producer && producer.hasPureTensorSemantics() && producer.isAllParallelLoops() &&
         readsOnly(producer, hasRereadableRoots);
}
}

void mlir::epic::collectFusionSites(const UnitEligibility &analysis, FusionSites &sites) {
  func::FuncOp func = analysis.func;
  func.walk([&](linalg::LinalgOp op) { addFusionSites(op, analysis, sites); });
}

SmallVector<FusionEdge>
mlir::epic::seedFusionEdges(const FusionSites &sites, const CsdModel &model,
                            const DenseSet<Operation *> &flashOps) {
  SmallVector<FusionEdge> crossUnitEdges, sameUnitEdges;
  std::optional<ComputeUnit> flashReader = model.kernelFlashReader();
  for (const auto &[edge, site] : sites) {
    auto producer = site->get().getDefiningOp<linalg::LinalgOp>();
    auto consumer = cast<linalg::LinalgOp>(site->getOwner());
    std::optional<ComputeUnit> placement = placementOf(producer);
    if (!placement)
      continue;
    bool sameUnit =
        placement == placementOf(consumer) && producer->getBlock() == consumer->getBlock() &&
        !isDenseOp(consumer) && producer.getNumLoops() == consumer.getNumLoops();
    if (sameUnit && !hasOtherReaders(site)) {
      sameUnitEdges.push_back(edge);
      continue;
    }
    bool isFlashProducer = placement == flashReader && flashOps.contains(producer);
    if (!isFlashProducer)
      continue;
    bool rereadable = hasRereadableRoots(producer->getResult(0));
    if (!sameUnit && !rereadable)
      continue;
    auto [nodes, recompute] = edge;
    if (recompute && (!rereadable || sites.contains(FusionEdge{nodes, false})))
      continue;
    if (sameUnit)
      sameUnitEdges.push_back(edge);
    else
      crossUnitEdges.push_back(edge);
  }
  return llvm::to_vector(llvm::concat<const FusionEdge>(crossUnitEdges, sameUnitEdges));
}

OwningOpRef<ModuleOp> mlir::epic::fusedClone(ModuleOp module, OpOperand *site, bool recompute) {
  IRMapping mapping;
  OwningOpRef<ModuleOp> clone(cast<ModuleOp>(module->clone(mapping)));
  auto source = cast<linalg::LinalgOp>(mapping.lookup(site->get().getDefiningOp()));
  auto target = cast<linalg::LinalgOp>(mapping.lookup(site->getOwner()));
  IRRewriter rewriter(target->getContext());
  if (recompute) {
    Value produced = source->getResult(0);
    rewriter.setInsertionPoint(target);
    source = cast<linalg::LinalgOp>(rewriter.clone(*source));
    for (OpOperand *input : target.getDpsInputOperands())
      if (input->get() == produced)
        input->set(source->getResult(0));
  }

  if (isDenseOp(target) && !target->hasAttr(annot::kDenseOps))
    target->setAttr(annot::kDenseOps, rewriter.getI64IntegerAttr(flopsPerPoint(*target.getBlock())));
  linalg::GenericOp producer = generalize(rewriter, source);
  linalg::GenericOp consumer = generalize(rewriter, target);
  rewriter.setInsertionPoint(consumer);
  consumer = linalg::deduplicateOperandsAndRemoveDeadResults(rewriter, consumer, false).value_or(consumer);

  while (OpOperand *fusedOperand = firstOperandFrom(consumer, producer)) {
    if (!linalg::areElementwiseOpsFusable(fusedOperand) || !consumerIsFirstReader(fusedOperand))
      return {};

    rewriter.setInsertionPoint(consumer);
    FailureOr<linalg::ElementwiseOpFusionResult> fused = linalg::fuseElementwiseOps(rewriter, fusedOperand);
    if (failed(fused))
      return {};
    Operation *fusedOp = fused->fusedOp;
    copyEpicAttributes(consumer, fusedOp);
    mergeNodeNumbers(fusedOp, {producer, consumer});

    for (auto [original, replacement] : fused->replacements)
      rewriter.replaceUsesWithIf(original, replacement, [&](OpOperand &use) {
        return use.getOwner() != fusedOp;
      });
    rewriter.eraseOp(consumer);
    consumer = cast<linalg::GenericOp>(fusedOp);
  }
  if (!producer->use_empty())
    return {};

  eraseDeadOps(consumer->getParentOfType<func::FuncOp>());
  return clone;
}
