// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_LIB_TRANSFORMS_LLVM_LOWERING_H
#define EPIC_LIB_TRANSFORMS_LLVM_LOWERING_H

#include "Epic/CsdModel.h"
#include "Epic/EpicOps.h"

#include <optional>

namespace mlir::epic {

inline ComputeUnit codegenUnit(const CsdModel &model, Operation *op) {
  return isa<TaskOp>(op) ? model.controlUnit() : cast<KernelOp>(op).getUnit();
}

inline std::optional<MemorySpace> stackSpace(const CsdModel &model, Operation *root) {
  auto kernel = dyn_cast<KernelOp>(root);
  if (kernel && model.kernelComputesInLocalMem(kernel.getUnit()))
    return kernel.getMemorySpace();
  return std::nullopt;
}

LogicalResult checkLlvmBodies(ProgramOp program, const CsdModel &model,
                              std::optional<ComputeUnit> target = std::nullopt);

void expandPipelinedLoops(Operation *root);
void expandComputeOps(Operation *root, const CsdModel &model, bool host = false);

}

#endif
