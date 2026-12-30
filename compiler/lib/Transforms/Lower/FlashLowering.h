// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_LIB_TRANSFORMS_LOWER_FLASHLOWERING_H
#define EPIC_LIB_TRANSFORMS_LOWER_FLASHLOWERING_H

#include "Epic/EpicOps.h"

#include "mlir/Dialect/SCF/IR/SCF.h"

namespace mlir::epic {

scf::IfOp selectionGuard(OpBuilder &builder, Location loc, Value mask, Value lower, Value upper, FlatSymbolRefAttr slot,
                         int64_t rowsPerPage);

SlotRefOp flashRootOf(Value buffer);

LogicalResult pipelineReads(ProgramOp program);
}

#endif
