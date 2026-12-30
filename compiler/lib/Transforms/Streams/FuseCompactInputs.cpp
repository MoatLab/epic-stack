// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "StreamBuilder.h"
#include "StreamScheduler.h"

#include "Analysis/ComputeOps.h"
#include "Analysis/DefUse.h"
#include "Analysis/WorkflowGraph.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/ADT/STLExtras.h"

using namespace mlir;
using namespace mlir::epic;

namespace {

bool isFusableProducer(linalg::LinalgOp producer, CompactOp compact) {
  std::optional<ComputeUnit> unit = placementOf(producer);
  bool readsTensor = llvm::any_of(producer.getDpsInputs(), [](Value input) {
    return isa<RankedTensorType>(input.getType());
  });
  return producer.hasPureTensorSemantics() && readsTensor && mapsElementsInOrder(producer) &&
         llvm::all_of(producer.getRegionOutputArgs(), [](Value arg) { return arg.use_empty(); }) &&
         producer->getBlock() == compact->getBlock() && (!unit || unit == placementOf(compact)) &&
         llvm::none_of(producer->getResults(), [&](Value result) { return hasDataUsers(result, compact); });
}

void eraseIn(CompactOp compact, unsigned k) {
  compact.getPayload().front().eraseArgument(k);
  compact.getInsMutable().erase(k);
}

void fuseProducer(RewriterBase &rewriter, CompactOp compact, linalg::LinalgOp producer) {
  mergeNodeNumbers(compact, {producer, compact});
  Block &payload = compact.getPayload().front();
  unsigned numIns = compact.getIns().size();
  IRMapping mapping;
  for (OpOperand *input : producer.getDpsInputOperands()) {
    BlockArgument arg = producer.getMatchingBlockArgument(input);
    if (!isa<ShapedType>(input->get().getType())) {
      mapping.map(arg, input->get());
      continue;
    }
    compact.getInsMutable().append(input->get());
    mapping.map(arg, payload.addArgument(arg.getType(), arg.getLoc()));
  }
  rewriter.setInsertionPointToStart(&payload);
  for (Operation &op : producer.getBlock()->without_terminator())
    rewriter.clone(op, mapping);
  Operation *producerYield = producer.getBlock()->getTerminator();
  for (unsigned k = numIns; k-- > 0;) {
    auto result = dyn_cast<OpResult>(compact.getIns()[k]);
    if (!result || result.getOwner() != producer)
      continue;
    payload.getArgument(k).replaceAllUsesWith(mapping.lookupOrDefault(
        producerYield->getOperand(result.getResultNumber())));
    eraseIn(compact, k);
  }
  for (OpResult result : producer->getResults())
    redirectDimUsers(rewriter, result, producer.getDpsInitOperand(result.getResultNumber())->get());
  rewriter.eraseOp(producer);
}

void mergeDuplicateIns(CompactOp compact) {
  Block &payload = compact.getPayload().front();
  for (unsigned k = compact.getIns().size(); k-- > 0;) {
    unsigned first = llvm::find(compact.getIns(), compact.getIns()[k]) - compact.getIns().begin();
    if (first == k)
      continue;
    payload.getArgument(k).replaceAllUsesWith(payload.getArgument(first));
    eraseIn(compact, k);
  }
}

void fuseProducers(RewriterBase &rewriter, CompactOp compact) {
  auto fusable = [&]() -> linalg::LinalgOp {
    for (Value in : compact.getIns())
      if (auto producer = in.getDefiningOp<linalg::LinalgOp>();
          producer && isFusableProducer(producer, compact))
        return producer;
    return nullptr;
  };
  while (linalg::LinalgOp producer = fusable())
    fuseProducer(rewriter, compact, producer);
  mergeDuplicateIns(compact);
  Operation *yield = compact.getPayload().front().getTerminator();
  if (yield->getNumOperands() != 2)
    return;
  if (auto select = yield->getOperand(1).getDefiningOp<arith::SelectOp>();
      select && select.getCondition() == yield->getOperand(0))
    yield->setOperand(1, select.getTrueValue());
}

}

void StreamScheduler::fuseCompactInputs() {
  IRRewriter rewriter(func.getContext());
  for (CompactOp compact : collectOps<CompactOp>(func))
    fuseProducers(rewriter, compact);
  eraseDeadOps(func);
}
