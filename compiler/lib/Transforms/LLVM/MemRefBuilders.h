// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_LIB_TRANSFORMS_LLVM_MEMREFBUILDERS_H
#define EPIC_LIB_TRANSFORMS_LLVM_MEMREFBUILDERS_H

#include "Epic/EpicOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"

namespace mlir::epic {

// Fixed scratch storage is reused across loop iterations.
inline memref::AllocaOp entryAlloca(Operation *op, int64_t count, Type elemType) {
  auto *scope = op->getParentOfType<func::FuncOp, TaskOp, KernelOp>();
  auto atStart = OpBuilder::atBlockBegin(&scope->getRegion(0).front());
  return memref::AllocaOp::create(atStart, op->getLoc(), MemRefType::get({count}, elemType));
}

// Indices select a prefix of the dimensions. The rest start at index zero.
inline Value byteAddr(OpBuilder &builder, Location loc, RankedMemRefValue buffer, ValueRange indices = {}) {
  Value base = memref::ExtractAlignedPointerAsIndexOp::create(builder, loc, buffer);
  auto metadata = memref::ExtractStridedMetadataOp::create(builder, loc, buffer);
  Value elems = metadata.getOffset();
  for (auto [index, stride] : llvm::zip_first(indices, metadata.getStrides()))
    elems = arith::AddIOp::create(builder, loc, elems, arith::MulIOp::create(builder, loc, index, stride));
  Bytes width = elemByteWidth(buffer.getType().getElementType());
  Value scale = arith::ConstantIndexOp::create(builder, loc, width);
  Value byteOffset = arith::MulIOp::create(builder, loc, elems, scale);
  return arith::AddIOp::create(builder, loc, base, byteOffset);
}

}

#endif
