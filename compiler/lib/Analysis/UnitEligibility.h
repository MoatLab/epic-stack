// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_LIB_ANALYSIS_UNITELIGIBILITY_H
#define EPIC_LIB_ANALYSIS_UNITELIGIBILITY_H

#include "Epic/CsdModel.h"
#include "Epic/EpicOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "llvm/ADT/DenseMap.h"

namespace mlir::epic {

LogicalResult checkTargets(ExternOp decl, const CsdModel &model);
LogicalResult checkUnitEligibility(func::FuncOp funcOp, const CsdModel &model);

void explainUnitRejections(Operation *op, const CsdModel &model, InFlightDiagnostic &diag);

class UnitEligibility {
public:
  UnitEligibility(func::FuncOp func, const CsdModel &model);

  const ComputeUnitList &operator[](Operation *op) const { return byOp.at(op); }

  func::FuncOp func;
  const CsdModel &model;

private:
  DenseMap<Operation *, ComputeUnitList> byOp;
};

bool isKernelComputation(Operation *op, ComputeUnit unit);

}

#endif
