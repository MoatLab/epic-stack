// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_LIB_ANALYSIS_WORKFLOWGRAPH_H
#define EPIC_LIB_ANALYSIS_WORKFLOWGRAPH_H

#include "Epic/EpicOps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"

#include <array>
#include <optional>

namespace mlir::epic {

LogicalResult forEachWorkflow(ModuleOp module, function_ref<LogicalResult(func::FuncOp)> visit);
LogicalResult checkScheduleInput(const Profile &profile, ModuleOp module);

ArrayRef<int64_t> nodeNumbers(Operation *op);
DenseI64ArrayAttr collectNodeNumbers(MLIRContext *ctx, ArrayRef<Operation *> members);
void mergeNodeNumbers(Operation *merged, ArrayRef<Operation *> members);
std::optional<int64_t> lastNodeNumber(Operation *op);

using NodePair = std::array<int64_t, 2>;

bool hasIndependentlyScheduledRegions(Operation *op);
bool hasSeparateBranches(Operation *op);
bool isTaskLevel(Operation *op);
bool isGraphNode(Operation *op);
bool isScalarOrShapeOp(Operation *op);
bool runsOnControl(Operation *op);

}

#endif
