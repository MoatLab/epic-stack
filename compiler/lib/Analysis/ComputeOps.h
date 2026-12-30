// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_LIB_ANALYSIS_COMPUTEOPS_H
#define EPIC_LIB_ANALYSIS_COMPUTEOPS_H

#include "Epic/EpicOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"

#include <optional>

namespace mlir::epic {

Value fillValueOf(Operation *op);
bool mapsElementsInOrder(linalg::LinalgOp op);

bool isComputeOp(Operation *op);
bool isDenseOp(Operation *op);
bool isScalarCompute(Operation *op);
SmallVector<Type, 4> arithmeticTypes(Operation *op);
Bytes widestElementBytes(Operation *op);
int64_t flopsPerPoint(Block &payload);

using CombineKind = arith::AtomicRMWKind;

std::optional<CombineKind> reductionKind(linalg::LinalgOp op, OpOperand *init);
std::optional<CombineKind> reductionKind(const StreamTie &tie);
std::optional<CombineKind> reductionKind(linalg::ReduceOp reduce);

}

#endif
