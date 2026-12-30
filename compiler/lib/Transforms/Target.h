// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_LIB_TRANSFORMS_TARGET_H
#define EPIC_LIB_TRANSFORMS_TARGET_H

#include "Epic/CsdModel.h"
#include "Epic/EpicOps.h"

#include "mlir/IR/BuiltinOps.h"

namespace mlir::epic {

inline FailureOr<ComputeUnit> targetUnit(ModuleOp module, const CsdModel &model, StringRef unitName,
                                         StringRef backend, StringRef pass) {
  if (unitName.empty())
    return module.emitError() << pass << ": requires target=<unit>";
  auto unit = model.findUnit(unitName);
  if (!unit)
    return module.emitError() << pass << ": target '" << unitName << "' names no unit of CSD model '"
                               << model.getName() << "'";
  const auto &actual = model.unitSpec(*unit).backend;
  if (!actual)
    return module.emitError() << pass << ": unit '" << unitName << "' of CSD model '"
                               << model.getName() << "' states no backend";
  if (actual != backend)
    return module.emitError() << pass << ": unit '" << unitName << "' does not state backend '"
                               << backend << "'";
  return *unit;
}

inline FailureOr<ProgramOp> singleProgram(ModuleOp module) {
  auto programs = module.getOps<ProgramOp>();
  if (!llvm::hasSingleElement(programs))
    return module.emitError("target emission requires exactly one Epic program per module");
  return *programs.begin();
}

}

#endif
