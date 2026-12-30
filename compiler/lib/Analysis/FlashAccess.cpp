// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "FlashAccess.h"

#include "Analysis/DefUse.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Transforms/RegionUtils.h"

#include <numeric>

using namespace mlir;
using namespace mlir::epic;

bool mlir::epic::readsFlashPerIter(Operation *node) {
  if (auto stream = dyn_cast<StreamOp>(node))
    if (llvm::any_of(stream.getWindows(), inFlash))
      return true;
  auto inside = [&](Value value) { return definedWithin(value, node); };
  bool reads = false;
  visitUsedValuesDefinedAbove(node->getRegions(), [&](OpOperand *use) {
    Operation *op = use->getOwner();
    if (!inFlash(use->get()))
      return;
    bool insideSliceOperand = isa<tensor::ExtractSliceOp, memref::SubViewOp>(op) &&
                              llvm::any_of(op->getOperands().drop_front(), inside);
    reads |= isa<GatherOp, StreamOp>(op) || insideSliceOperand;
  });
  return reads;
}

// Find the guaranteed alignment in elements, capped at one page.
static int64_t pageAlignment(Value index, int64_t page) {
  if (page == 1)
    return 1;
  if (auto c = getConstantIntValue(index))
    return std::gcd(page, *c);
  if (auto add = index.getDefiningOp<arith::AddIOp>())
    return pageAlignment(add.getRhs(), pageAlignment(add.getLhs(), page));
  if (auto mul = index.getDefiningOp<arith::MulIOp>()) {
    int64_t factor = pageAlignment(mul.getLhs(), page);
    return factor * pageAlignment(mul.getRhs(), page / factor);
  }
  if (auto iv = dyn_cast<BlockArgument>(index); iv && iv.getArgNumber() == 0) {
    if (auto bounds = sequentialLoopBounds(iv.getOwner()->getParentOp()))
      return pageAlignment(bounds->step, pageAlignment(bounds->lower, page));
  }
  return 1;
}

int64_t mlir::epic::maxPageInset(Value start, int64_t pageElems) {
  if (auto offset = getConstantIntValue(start))
    return *offset % pageElems;
  return pageElems - pageAlignment(start, pageElems);
}

int64_t mlir::epic::pageElemsOf(const CsdModel &model, Type elemType) {
  return model.flash().pageBytes / elemByteWidth(elemType);
}

FailureOr<PageGeometry> mlir::epic::pageGeometryOf(const CsdModel &model, ShapedType type) {
  ArrayRef<int64_t> rowShape = type.getShape().drop_front();
  if (ShapedType::isDynamicShape(rowShape))
    return failure();
  int64_t rowElems = ShapedType::getNumElements(rowShape);
  Bytes rowBytes = rowElems * elemByteWidth(type.getElementType());
  if (rowBytes <= 0 || model.flash().pageBytes % rowBytes != 0)
    return failure();
  return PageGeometry{rowElems, pageElemsOf(model, type.getElementType()), model.flash().pageBytes / rowBytes};
}

FailureOr<PageGeometry> mlir::epic::pageGeometryOf(const CsdModel &model, StreamOp stream) {
  if (stream.getDim() != 0)
    return failure();
  return pageGeometryOf(model, stream.getSource().getType());
}
