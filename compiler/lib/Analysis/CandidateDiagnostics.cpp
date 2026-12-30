// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "Analysis/CandidateDiagnostics.h"

#include <algorithm>

using namespace mlir;
using namespace mlir::epic;

static constexpr StringLiteral kOutcome = "epic.outcome";

DiagnosticCapture::DiagnosticCapture(MLIRContext *ctx)
    : diagHandler(ctx, [this](Diagnostic &diag) {
        if (diag.getSeverity() == DiagnosticSeverity::Error)
          worst = std::max(worst, classify(diag));
        captured.push_back(std::move(diag));
        return success();
      }) {}

Outcome DiagnosticCapture::classify(Diagnostic &diag) {
  auto &metadata = diag.getMetadata();
  if (metadata.empty() || metadata.front().getKind() != DiagnosticArgument::DiagnosticArgumentKind::String ||
      metadata.front().getAsString() != kOutcome)
    return Outcome::fault;
  if (metadata.size() > 2) {
    double ratio = metadata[2].getAsDouble();
    excess.maxRatio = std::max(excess.maxRatio, ratio);
    excess.ratioSum += ratio;
  }
  return Outcome(metadata[1].getAsInteger());
}

StringRef mlir::epic::stringifyOutcome(Outcome outcome) {
  switch (outcome) {
  case Outcome::success:
    return "evaluated";
  case Outcome::infeasible:
    return "infeasible";
  case Outcome::intractable:
    return "intractable";
  case Outcome::malformed:
    return "malformed";
  case Outcome::fault:
    return "fault";
  }
  llvm_unreachable("every Outcome has a name");
}

InFlightDiagnostic mlir::epic::emitOutcome(Operation *op, Outcome outcome) {
  auto diag = mlir::emitError(op->getLoc());
  auto &metadata = diag.getUnderlyingDiagnostic()->getMetadata();
  metadata.emplace_back(kOutcome);
  metadata.emplace_back(int(outcome));
  return diag;
}

void mlir::epic::emitCapturedDiagnostics(MLIRContext *ctx, MutableArrayRef<Diagnostic> diags) {
  for (Diagnostic &diag : diags)
    ctx->getDiagEngine().emit(std::move(diag));
}

InFlightDiagnostic mlir::epic::emitMemExcess(Operation *op, double ratio) {
  auto diag = emitOutcome(op, Outcome::infeasible);
  diag.getUnderlyingDiagnostic()->getMetadata().emplace_back(ratio);
  return diag;
}
