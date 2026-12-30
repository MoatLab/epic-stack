// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_LIB_TRANSFORMS_COST_EXECUTIONCOST_H
#define EPIC_LIB_TRANSFORMS_COST_EXECUTIONCOST_H

#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/DenseSet.h"

namespace mlir::epic {

class CsdModel;
class ProgramOp;

struct ExecutionCost {
  int64_t runtimeNs;
  DenseSet<Location> uncosted;
  unsigned numUnknownRegions = 0;
  unsigned numUnsizedEvents = 0;

  void writeTo(ModuleOp module) const;
};

FailureOr<ExecutionCost> estimateCost(ProgramOp program, const CsdModel &model);

}

#endif
