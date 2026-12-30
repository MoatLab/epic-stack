// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_LIB_ANALYSIS_STREAMMEMORY_H
#define EPIC_LIB_ANALYSIS_STREAMMEMORY_H

#include "Epic/CsdModel.h"
#include "Epic/EpicOps.h"
#include "epic_types.h"

namespace mlir::epic {

struct PageGeometry;
class SizeResolver;

Bytes workerBudget(Operation *op, ComputeUnit unit, int64_t numWorkers,
                   const CsdModel &model, SizeResolver &resolver);

int64_t maskedWindowLimit(StreamOp stream, const PageGeometry &geometry,
                          const CsdModel &model, SizeResolver &resolver);

template <typename Entry> IntegerType tableElemType(MLIRContext *ctx) {
  return IntegerType::get(ctx, 8 * sizeof(Entry));
}

struct ChannelReaderBuffers {
  ChannelReaderBuffers(StreamOp stream, const PageGeometry &geometry, int64_t entries, MemorySpace space);

  MemRefType masks;
  MemRefType ordinalWindow, addrWindow, segmentBounds;
  MemRefType packStart;

  Bytes maskedWindowBytes() const;
  MemRefType spanMaskType(StreamOp stream, const CsdModel &model) const;
};

}

#endif
