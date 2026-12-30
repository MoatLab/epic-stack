// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "PlanEvaluator.h"

#include "Epic/Passes.h"
#include "Transforms/Streams/StreamScheduler.h"

#include "mlir/IR/Verifier.h"
#include "mlir/Pass/PassInstrumentation.h"

#include <chrono>

using namespace mlir;
using namespace mlir::epic;
using namespace mlir::epic::search;

void Evaluation::reject(StringRef pass, DiagnosticCapture &scope) {
  outcome = scope.outcome();
  failingPass = pass.str();
  diags = std::move(scope.captured);
  excess = scope.excess;
}

PlanEvaluator::PlanEvaluator(MLIRContext *context, const PlanSpace &space, bool measureTime)
    : space(space), measureTime(measureTime), lowering(context) {
  struct PassFailureRecorder : PassInstrumentation {
    explicit PassFailureRecorder(std::string &name) : name(name) {}
    void runAfterPassFailed(Pass *pass, Operation *) override {
      if (name.empty())
        name = pass->getArgument().str();
    }
    std::string &name;
  };
  lowering.enableVerifier(false);
  lowering.addInstrumentation(std::make_unique<PassFailureRecorder>(failingPass));
  buildCandidatePipeline(lowering);
}

void PlanEvaluator::evaluate(const Candidate &candidate, Evaluation &result) {
  using Clock = std::chrono::steady_clock;
  Clock::time_point start = measureTime ? Clock::now() : Clock::time_point{};
  auto elapsed = [&] {
    if (!measureTime)
      return 0.0;
    auto now = Clock::now();
    std::chrono::duration<double> duration = now - start;
    start = now;
    return duration.count();
  };

  OwningOpRef<ModuleOp> clone = space.placedClone(candidate);
  result.cloneSeconds = elapsed();
  DiagnosticCapture scope(lowering.getContext());
  auto func = llvm::getSingleElement(clone->getOps<func::FuncOp>());
  StreamScheduler scheduler{func, space.model, candidate.streams};
  StringRef rejected = scheduler.run();
  result.refineSeconds = elapsed();
  if (!rejected.empty()) {
    result.reject(rejected, scope);
    return;
  }
  result.streamPlan.emplace(std::move(scheduler.plan));

  failingPass.clear();
  bool rejectedPlan = failed(lowering.run(*clone)) || failed(verify(*clone));
  result.lowerSeconds = elapsed();
  if (rejectedPlan) {
    result.reject(failingPass.empty() ? "epic-lower-candidate" : failingPass, scope);
    return;
  }

  auto cost = estimateCost(llvm::getSingleElement(clone->getOps<ProgramOp>()), space.model);
  result.costSeconds = elapsed();
  if (failed(cost))
    result.reject("epic-search-candidates", scope);
  else
    result.estimate = std::move(*cost);
}
