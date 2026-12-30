// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "Lowering.h"

#include "Analysis/BufferAccess.h"
#include "Analysis/CandidateDiagnostics.h"

#include "Epic/EpicDialect.h"
#include "Epic/Passes.h"

namespace mlir {
namespace epic {
#define GEN_PASS_DEF_CHECKLLVMBODIES
#include "Epic/Passes.h.inc"
}
}

using namespace mlir;
using namespace mlir::epic;

static LogicalResult checkLlvmOp(Operation *op, Operation *root, std::optional<MemorySpace> stack) {
  auto contiguous = [](RankedMemRefValue buffer) {
    return contiguousTrailingDims(buffer) == buffer.getType().getRank();
  };
  if (auto call = dyn_cast<CallExternalOp>(op)) {
    for (auto [idx, operand] : llvm::enumerate(call.getOperands()))
      if (auto buffer = dyn_cast<RankedMemRefValue>(operand); buffer && !contiguous(buffer))
        return emitOutcome(call, Outcome::infeasible)
               << "passes operand " << idx << " as " << buffer.getType()
               << ", which its type does not make row-major contiguous";
  } else if (auto alloc = dyn_cast<memref::AllocOp>(op)) {
    if (op->getParentOp() != root)
      return emitOutcome(op, Outcome::infeasible) << "is inside a loop or branch";
    if (stack && memSpaceOf(alloc.getType()) != stack)
      return emitOutcome(op, Outcome::infeasible)
             << "cannot allocate " << alloc.getType() << " on the worker stack";
  }
  return success();
}

LogicalResult mlir::epic::checkLlvmBodies(ProgramOp program, const CsdModel &model,
                                          std::optional<ComputeUnit> target) {
  bool rejected = false;
  for (Operation &root : program.getOps()) {
    if (!isa<TaskOp, KernelOp>(root))
      continue;
    ComputeUnit unit = codegenUnit(model, &root);
    if ((target && unit != *target) || model.unitSpec(unit).backend != kLlvmBackend)
      continue;
    auto stack = stackSpace(model, &root);
    WalkResult check = root.walk([&](Operation *op) -> WalkResult {
      return checkLlvmOp(op, &root, stack);
    });
    rejected |= check.wasInterrupted();
  }
  return failure(rejected);
}

namespace {

struct CheckLlvmBodiesPass : public epic::impl::CheckLlvmBodiesBase<CheckLlvmBodiesPass> {
  void runOnOperation() override {
    const auto &model = csdModel(&getContext());
    for (ProgramOp program : getOperation().getOps<ProgramOp>())
      if (failed(checkLlvmBodies(program, model)))
        signalPassFailure();
  }
};

}
