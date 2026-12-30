// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_LIB_ANALYSIS_FLASHACCESS_H
#define EPIC_LIB_ANALYSIS_FLASHACCESS_H

#include "Epic/EpicAttrs.h"
#include "Epic/EpicOps.h"
#include "Epic/CsdModel.h"

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Support/LogicalResult.h"

namespace mlir::epic {

bool readsFlashPerIter(Operation *node);

struct PageGeometry {
  int64_t rowElems;
  int64_t pageElems;
  int64_t rowsPerPage;
};

FailureOr<PageGeometry> pageGeometryOf(const CsdModel &model, ShapedType type);
FailureOr<PageGeometry> pageGeometryOf(const CsdModel &model, StreamOp stream);

int64_t maxPageInset(Value start, int64_t pageElems);

int64_t pageElemsOf(const CsdModel &model, Type elemType);

}

#endif
