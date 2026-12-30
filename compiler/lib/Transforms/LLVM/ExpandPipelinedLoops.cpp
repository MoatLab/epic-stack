// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "Lowering.h"

#include "Epic/EpicOps.h"
#include "Epic/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"

namespace mlir {
namespace epic {
#define GEN_PASS_DEF_EXPANDPIPELINEDLOOPS
#include "Epic/Passes.h.inc"
}
}

using namespace mlir;
using namespace mlir::epic;

namespace {

void expandLoop(RewriterBase &rewriter, PipelinedForOp pipelined) {
  Location loc = pipelined.getLoc();
  Value lower = pipelined.getLowerBound(), upper = pipelined.getUpperBound(), step = pipelined.getStep();
  ArrayRef<int64_t> leads = pipelined.getLeads();
  unsigned lastStage = leads.size() - 1;
  auto iterAhead = [&](OpBuilder &builder, Value iv, int64_t lead) -> Value {
    Value leadOffset = arith::MulIOp::create(
        builder, loc, step, arith::ConstantIndexOp::create(builder, loc, lead));
    return arith::AddIOp::create(builder, loc, iv, leadOffset);
  };
  auto cloneStage = [&](OpBuilder &builder, unsigned stage, Value iv, IRMapping &atIter) {
    Block &block = pipelined.getStages()[stage].front();
    atIter.map(block.getArgument(0), iv);
    for (Operation &op : block.without_terminator())
      builder.clone(op, atIter);
  };

  rewriter.setInsertionPoint(pipelined);
  for (unsigned stage = 0; stage < lastStage; ++stage) {
    if (leads[stage] == 0)
      continue;
    Value prologueUpper = arith::MinSIOp::create(
        rewriter, loc, iterAhead(rewriter, lower, leads[stage]), upper);
    scf::ForOp::create(rewriter, loc, lower, prologueUpper, step, ValueRange(),
                       [&](OpBuilder &builder, Location, Value iv, ValueRange) {
                         IRMapping atIter;
                         cloneStage(builder, stage, iv, atIter);
                         scf::YieldOp::create(builder, loc);
                       });
  }
  auto steadyLoop = scf::ForOp::create(
      rewriter, loc, lower, upper, step, pipelined.getInitArgs(),
      [&](OpBuilder &builder, Location, Value iv, ValueRange carried) {
        for (unsigned stage = 0; stage < lastStage; ++stage) {
          IRMapping atIter;
          if (leads[stage] == 0) {
            cloneStage(builder, stage, iv, atIter);
            continue;
          }
          Value iteration = iterAhead(builder, iv, leads[stage]);
          Value inRange = arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::slt, iteration, upper);
          auto stageIf = scf::IfOp::create(builder, loc, inRange, false);
          OpBuilder thenBuilder(stageIf.thenBlock()->getTerminator());
          cloneStage(thenBuilder, stage, iteration, atIter);
        }
        IRMapping mapping;
        mapping.map(pipelined.getRegionIterArgs(), carried);
        cloneStage(builder, lastStage, iv, mapping);
        SmallVector<Value> yieldValues;
        for (Value yielded : pipelined.getYieldedValues())
          yieldValues.push_back(mapping.lookupOrDefault(yielded));
        scf::YieldOp::create(builder, loc, yieldValues);
      });
  rewriter.replaceOp(pipelined, steadyLoop.getResults());
}

struct ExpandPipelinedLoopsPass : public epic::impl::ExpandPipelinedLoopsBase<ExpandPipelinedLoopsPass> {
  void runOnOperation() override { expandPipelinedLoops(getOperation()); }
};

}

void mlir::epic::expandPipelinedLoops(Operation *root) {
  IRRewriter rewriter(root->getContext());
  root->walk([&](PipelinedForOp loop) { expandLoop(rewriter, loop); });
}
