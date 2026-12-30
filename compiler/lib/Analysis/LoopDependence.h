// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_LIB_ANALYSIS_LOOPDEPENDENCE_H
#define EPIC_LIB_ANALYSIS_LOOPDEPENDENCE_H

#include "Epic/EpicOps.h"

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"

#include <optional>

namespace mlir::epic {

bool mayOverlapLaterIter(const HyperrectangularSlice &slice,
                         const HyperrectangularSlice &later, scf::ForOp loop);
bool readsCarriedRange(TransferOp transfer, Operation *loop);

struct CarryAccess {
  unsigned pos;
  unsigned dim = 0;
  SmallVector<Operation *, 2> accesses;
};

struct ScatterSplit {
  SmallVector<CarryAccess, 1> writes;
  int64_t inductionCoefficient = 0;
  int64_t chunkUnit;
};

std::optional<ScatterSplit> scatterSplitOf(scf::ForOp loop);

}

#endif
