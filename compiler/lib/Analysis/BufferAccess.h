// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_LIB_ANALYSIS_BUFFERACCESS_H
#define EPIC_LIB_ANALYSIS_BUFFERACCESS_H

#include "Epic/EpicOps.h"

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Value.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"
#include "mlir/Support/LLVM.h"

#include <cstdint>
#include <optional>

namespace mlir {
namespace bufferization {
class AnalysisState;
}
namespace epic {

// Includes forwarding uses. Preserve each operand's own alias and position.
SmallVector<OpOperand *> aliasUses(Value buffer);

SmallVector<AsyncTransferOpInterface> transfersFor(AsyncWaitOpInterface wait);

OpOperand *equivalentOperand(Value value, const bufferization::AnalysisState &state);

inline MemorySpaceAttr taskBufferSpace(Type type) {
  return MemorySpaceAttr::get(type.getContext(), kTaskSpace);
}

bool isContiguousTensor(Value tensor);

Value stripCastsAndTies(Value buffer);

int64_t contiguousTrailingDims(Value buffer);

int64_t dmaOuterRank(DmaStartOp dma);

std::optional<HyperrectangularSlice> accessedSlice(Operation *op);
}
}

#endif
