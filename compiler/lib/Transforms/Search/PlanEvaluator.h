// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_LIB_TRANSFORMS_SEARCH_PLANEVALUATOR_H
#define EPIC_LIB_TRANSFORMS_SEARCH_PLANEVALUATOR_H

#include "PlanSpace.h"

#include "Analysis/CandidateDiagnostics.h"
#include "Transforms/Cost/ExecutionCost.h"

#include "mlir/Pass/PassManager.h"

#include <optional>
#include <string>

namespace mlir::epic::search {

struct Evaluation {
  Outcome outcome = Outcome::success;
  std::string failingPass;
  SmallVector<Diagnostic> diags;
  MemoryExcess excess;
  std::optional<ExecutionCost> estimate;
  unsigned index = 0;
  std::optional<StreamPlan> streamPlan;
  double cloneSeconds = 0, refineSeconds = 0, lowerSeconds = 0, costSeconds = 0;

  void reject(StringRef pass, DiagnosticCapture &scope);
  auto errors() const {
    return llvm::make_filter_range(diags, [](const Diagnostic &diag) {
      return diag.getSeverity() == DiagnosticSeverity::Error;
    });
  }
  std::optional<int64_t> runtimeNs() const {
    return estimate ? std::optional(estimate->runtimeNs) : std::nullopt;
  }
  bool exceedsMem() const { return excess.maxRatio > 0; }
};

class PlanEvaluator {
public:
  PlanEvaluator(MLIRContext *context, const PlanSpace &space, bool measureTime);

  void evaluate(const Candidate &candidate, Evaluation &result);

private:
  const PlanSpace &space;
  bool measureTime;
  std::string failingPass;
  PassManager lowering;
};

}

#endif
