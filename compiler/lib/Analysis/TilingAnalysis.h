// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_LIB_ANALYSIS_TILINGANALYSIS_H
#define EPIC_LIB_ANALYSIS_TILINGANALYSIS_H

#include "ComputeOps.h"

namespace mlir::epic {

bool hasThreadedCarry(StreamOp stream);

bool isSplittableStream(StreamOp stream);

OpOperand *packScanOperand(CompactOp compact, int64_t rank = 1);

struct TilingOption {
  enum Kind { Parallel, Reduction, Ordered };
  unsigned iterDim;
  unsigned srcOperand;
  SmallVector<std::optional<unsigned>, 4> operandDims;
  SmallVector<CombineKind, 1> reductions;
  Kind kind = Parallel;
};

SmallVector<TilingOption> getTilingOptions(Operation *op);
bool canTileAcrossWorkers(ArrayRef<TilingOption> options);
bool canTileAcrossWorkers(Operation *op);

}

#endif
