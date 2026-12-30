// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_LIB_ANALYSIS_CANDIDATEDIAGNOSTICS_H
#define EPIC_LIB_ANALYSIS_CANDIDATEDIAGNOSTICS_H

#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Operation.h"

#include <tuple>

namespace mlir {
namespace epic {

enum class Outcome { success, infeasible, intractable, malformed, fault };

StringRef stringifyOutcome(Outcome outcome);

struct MemoryExcess {
  double maxRatio = 0, ratioSum = 0;

  auto penalty() const { return std::tie(maxRatio, ratioSum); }
};

InFlightDiagnostic emitOutcome(Operation *op, Outcome outcome);

void emitCapturedDiagnostics(MLIRContext *ctx, MutableArrayRef<Diagnostic> diags);

InFlightDiagnostic emitMemExcess(Operation *op, double ratio);

class DiagnosticCapture {
public:
  explicit DiagnosticCapture(MLIRContext *ctx);

  Outcome outcome() const { return worst == Outcome::success ? Outcome::fault : worst; }

  MemoryExcess excess;
  SmallVector<Diagnostic> captured;

private:
  Outcome classify(Diagnostic &diag);
  Outcome worst = Outcome::success;
  ScopedDiagnosticHandler diagHandler;
};
}
}

#endif
