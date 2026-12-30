// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_LIB_TRANSFORMS_STREAMS_STREAMBUILDER_H
#define EPIC_LIB_TRANSFORMS_STREAMS_STREAMBUILDER_H

#include "Analysis/TilingAnalysis.h"

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/ADT/MapVector.h"

namespace mlir::epic {

Value emptyWindow(OpBuilder &builder, Location loc, Value whole, int64_t dim, Value length);

struct StreamOperands {
  Value src;
  SmallVector<Value> windows, inits, packs;
  SmallVector<int64_t> windowDims;
  SmallVector<Attribute> combiners;
  Value packCount;

  void addWindow(Value init, int64_t dim) {
    windows.push_back(init);
    windowDims.push_back(dim);
  }
};

StreamOp createStream(OpBuilder &builder, Location loc, const StreamOperands &operands, int64_t dim,
                      IntegerAttr logicalLen = IntegerAttr());

void insertTileRead(StreamOp compute, int64_t batchRows, bool separate);

TransferOp createTransferToEmpty(OpBuilder &builder, Location loc, Value src, Value mask = Value());

void redirectDimUsers(RewriterBase &rewriter, Value result, Value init);

using StreamGroup = llvm::SmallMapVector<Operation *, TilingOption, 1>;

struct ScatterSplit;
void createScatterStream(scf::ForOp loop, const ScatterSplit &split);

void createGroupStreams(MutableArrayRef<StreamGroup> groups);

}

#endif
