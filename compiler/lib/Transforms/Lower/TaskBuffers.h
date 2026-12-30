// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_LIB_TRANSFORMS_LOWER_TASKBUFFERS_H
#define EPIC_LIB_TRANSFORMS_LOWER_TASKBUFFERS_H

#include "Epic/EpicOps.h"
#include "Epic/CsdModel.h"

#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Value.h"

namespace mlir::epic {

void propagateMemSpace(Value buffer, MemorySpaceAttr space = {});
Type withSpaceOf(Type type, Value like);

Value allocationBoundBytes(OpBuilder &builder, Location loc, ShapedValue buffer, ArrayRef<Value> extents);

memref::AllocOp allocByteStorage(OpBuilder &builder, memref::AllocOp original, OpFoldResult bytes,
                                 IntegerAttr alignment);

void promoteKernelBuffers(TaskOp task);

Value allocPromotedView(OpBuilder &builder, Location loc, Value model, MemorySpace space);

}

#endif
