// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "StreamScheduler.h"
#include "StreamBuilder.h"

#include "Analysis/BufferAccess.h"
#include "Analysis/DefUse.h"
#include "Analysis/SizeAnalysis.h"
#include "Analysis/WorkflowGraph.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/ViewLikeInterfaceUtils.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"
#include "llvm/ADT/DenseMap.h"

using namespace mlir;
using namespace mlir::epic;

namespace {

using Variable = ValueBoundsConstraintSet::Variable;

struct FlashReadPlan {
  SmallVector<Operation *> readers;
  Value src;
  SmallVector<OpFoldResult> offsets, sizes;
  Operation *anchor;

  void hoist(Bytes pageBytes) {
    SmallVector<Value> indices{src};
    for (OpFoldResult entry : llvm::concat<const OpFoldResult>(offsets, sizes))
      if (Value index = dyn_cast<Value>(entry))
        indices.push_back(index);
    if (Operation *loop = outermostInvariantLoop(anchor, indices))
      widenOver(loop, pageBytes);
  }

  bool coversWholeDim(int64_t dim) const {
    return isConstantIntValue(offsets[dim], 0) && isDimSizeOf(sizes[dim], src, dim);
  }

  void widenToWhole(int64_t dim) {
    OpBuilder builder(anchor->getContext());
    builder.setInsertionPointAfterValue(src);
    offsets[dim] = builder.getIndexAttr(0);
    sizes[dim] = tensor::getMixedSize(builder, anchor->getLoc(), src, dim);
  }

  void makeContiguousFrom(unsigned dim) {
    while (dim < sizes.size() && isConstantIntValue(sizes[dim], 1))
      ++dim;
    for (unsigned inner = dim + 1; inner < sizes.size(); ++inner)
      if (!coversWholeDim(inner))
        widenToWhole(inner);
  }

  void fillGaps(Bytes pageBytes) {
    auto type = cast<RankedTensorType>(src.getType());
    auto layout = MemRefType::get(type.getShape(), type.getElementType());
    auto strides = layout.getStridesAndOffset().first;
    Bytes elemBytes = elemByteWidth(type.getElementType());
    auto first = llvm::find_if(strides, [&](int64_t stride) {
      return !ShapedType::isDynamic(stride) && stride * elemBytes < pageBytes;
    });
    makeContiguousFrom(first - strides.begin());
  }

  void clampTo(int64_t dim, OpFoldResult low, OpFoldResult high) {
    OpBuilder builder(anchor);
    Location loc = anchor->getLoc();
    AffineExpr d0, d1, d2;
    bindDims(builder.getContext(), d0, d1, d2);
    AffineExpr zero = builder.getAffineConstantExpr(0);
    auto map = [&](unsigned dims, ArrayRef<AffineExpr> exprs) {
      return AffineMap::get(dims, 0, exprs, builder.getContext());
    };
    OpFoldResult dimSize = tensor::getMixedSize(builder, loc, src, dim);
    OpFoldResult span =
        affine::makeComposedFoldedAffineMax(builder, loc, map(2, {d1 - d0, zero}), {low, high});
    sizes[dim] = affine::makeComposedFoldedAffineMin(builder, loc, map(2, {d0, d1}), {span, dimSize});
    OpFoldResult start =
        affine::makeComposedFoldedAffineMin(builder, loc, map(3, {d0, d1 - d2}), {low, dimSize, sizes[dim]});
    offsets[dim] = affine::makeComposedFoldedAffineMax(builder, loc, map(1, {d0, zero}), {start});
  }

  Variable unclampedStart(int64_t dim) const;
  void widenOver(Operation *loop, Bytes pageBytes);
};

// Bound the requested interval before clamping the combined read to the file.
Variable FlashReadPlan::unclampedStart(int64_t dim) const {
  auto value = dyn_cast<Value>(offsets[dim]);
  Variable start(offsets[dim]);
  AffineExpr d0, d1;
  bindDims(anchor->getContext(), d0, d1);
  auto unclamp = [&](auto op, auto isLimit) {
    if (!op || op.getMap().getNumResults() != 2)
      return;
    for (unsigned limit : {0, 1}) {
      if (!isLimit(Variable(op.getMap().getSubMap({limit}), op.getOperands())))
        continue;
      AffineMap rest = op.getMap().getSubMap({1 - limit});
      start = Variable(rest, op.getOperands());
      value = op->getNumOperands() == 1 && isa<AffineDimExpr, AffineSymbolExpr>(rest.getResult(0))
                  ? op->getOperand(0)
                  : Value();
      return;
    }
  };
  if (value)
    unclamp(value.getDefiningOp<affine::AffineMaxOp>(), [&](Variable limit) {
      return ValueBoundsConstraintSet::compare(
          limit, ValueBoundsConstraintSet::EQ, Variable(Builder(anchor).getIndexAttr(0)));
    });
  if (value)
    unclamp(value.getDefiningOp<affine::AffineMinOp>(), [&](Variable limit) {
      Variable endOfRead(AffineMap::get(2, 0, d0 + d1), ArrayRef{limit, Variable(sizes[dim])});
      return isDimSizeOf(endOfRead, src, dim);
    });
  return start;
}

void FlashReadPlan::widenOver(Operation *loop, Bytes pageBytes) {
  bool conditional = !alwaysExecutesIn(anchor, loop->getBlock());
  anchor = loop;
  OpBuilder builder(loop);
  Location loc = loop->getLoc();
  auto inside = [&](OpFoldResult entry) {
    auto value = dyn_cast<Value>(entry);
    return value && definedWithin(value, loop);
  };
  AffineExpr d0, d1;
  bindDims(builder.getContext(), d0, d1);
  for (auto [dim, offset, size] : llvm::enumerate(offsets, sizes)) {
    if (!conditional && !inside(offset) && !inside(size))
      continue;
    Variable start = unclampedStart(dim);
    FailureOr<ReifiedDimSize> low = DimSizeBounds(start, loop).lowerBound();
    Variable end(AffineMap::get(2, 0, d0 + d1), ArrayRef<Variable>{start, Variable(size)});
    FailureOr<ReifiedDimSize> high = DimSizeBounds(end, loop).upperBound();
    if (failed(low) || failed(high)) {
      widenToWhole(dim);
      continue;
    }
    clampTo(dim, low->materialize(builder, loc), high->materialize(builder, loc));
  }
  fillGaps(pageBytes);
}

bool mergeInto(FlashReadPlan &into, const FlashReadPlan &next, Bytes pageBytes) {
  FlashReadPlan merged{{}, into.src, into.offsets, into.sizes, into.anchor};
  OpBuilder builder(into.anchor);
  bool contained = true;
  for (auto [dim, offset, size] : llvm::enumerate(merged.offsets, merged.sizes)) {
    if (into.coversWholeDim(dim))
      continue;
    auto delta = constantDelta(offset, next.offsets[dim]);
    if (delta == 0 && size == next.sizes[dim])
      continue;
    std::optional<int64_t> firstSize = getConstantIntValue(size);
    std::optional<int64_t> other = getConstantIntValue(next.sizes[dim]);
    if (!delta || !firstSize || !other)
      return false;
    int64_t shift = std::min<int64_t>(0, *delta);
    int64_t span = std::max(*firstSize, *delta + *other) - shift;
    if (span == *firstSize)
      continue;
    if (into.anchor->getBlock() != next.anchor->getBlock())
      return false;
    contained = false;
    size = builder.getIndexAttr(span);
    offset = affine::makeComposedFoldedAffineApply(
        builder, into.anchor->getLoc(), builder.getAffineDimExpr(0) + shift, {offset});
  }
  if (!contained) {
    merged.makeContiguousFrom(0);
    std::optional<SmallVector<int64_t>> sizes = getConstantIntValues(merged.sizes);
    if (!sizes)
      return false;
    Bytes bytes = ShapedType::getNumElements(*sizes) * elemByteWidth(getElementTypeOrSelf(merged.src));
    if (bytes > pageBytes)
      return false;
    into.offsets = std::move(merged.offsets);
    into.sizes = std::move(merged.sizes);
  }
  llvm::append_range(into.readers, next.readers);
  return true;
}

void mergeReads(std::vector<FlashReadPlan> &reads, Bytes pageBytes, DominanceInfo &dominance) {
  if (reads.size() < 2)
    return;
  std::vector<FlashReadPlan> merged;
  for (FlashReadPlan &read : reads)
    if (llvm::none_of(merged, [&](FlashReadPlan &first) {
          return first.src == read.src && dominance.dominates(first.anchor, read.anchor) &&
                 mergeInto(first, read, pageBytes);
        }))
      merged.push_back(std::move(read));
  reads = std::move(merged);
}

SmallVector<Value> sourceIndices(IRRewriter &rewriter, Location loc, tensor::ExtractSliceOp slice,
                                ArrayRef<OpFoldResult> indices) {
  SmallVector<Value> result;
  affine::resolveIndicesIntoOpWithOffsetsAndStrides(
      rewriter, loc, slice.getMixedOffsets(), slice.getMixedStrides(), slice.getDroppedDims(), indices, result);
  return result;
}

void foldSliceIntoExtract(func::FuncOp func) {
  IRRewriter rewriter(func.getContext());
  func.walk([&](tensor::ExtractOp elem) {
    auto slice = elem.getTensor().getDefiningOp<tensor::ExtractSliceOp>();
    if (!slice || !inFlash(slice.getSource()) || !isGraphNode(elem))
      return;
    if (auto stream = elem->getParentOfType<StreamOp>(); stream && !definedWithin(slice, stream))
      return;
    rewriter.setInsertionPoint(elem);
    auto indices = sourceIndices(rewriter, elem.getLoc(), slice, getAsOpFoldResult(elem.getIndices()));
    elem.getTensorMutable().assign(slice.getSource());
    elem.getIndicesMutable().assign(indices);
  });
}

Value readSlice(OpBuilder &builder, Location loc, Value src, RankedTensorType type,
                ArrayRef<OpFoldResult> offsets, ArrayRef<OpFoldResult> sizes) {
  SmallVector<OpFoldResult> strides(sizes.size(), builder.getIndexAttr(1));
  Value slice = tensor::ExtractSliceOp::create(
      builder, loc, withLocation(type, DataLocation::flash), src, offsets, sizes, strides);
  return createTransferToEmpty(builder, loc, slice).getResult();
}

void splitGatherIntoRowReads(GatherOp gather, Value src, tensor::ExtractSliceOp slice) {
  IRRewriter rewriter(gather);
  Location loc = gather.getLoc();
  Value indices = gather.getIndices();
  auto idx = [&](int64_t value) -> Value { return arith::ConstantIndexOp::create(rewriter, loc, value); };
  auto rowLoop = scf::ForOp::create(
      rewriter, loc, idx(0), dimValue(rewriter, loc, indices, 0), idx(1), gather.getInit());
  copyEpicAttributes(gather, rowLoop);
  rewriter.setInsertionPointToStart(rowLoop.getBody());
  Value at = rowLoop.getInductionVar();
  Value rowIdx = loadIdx(rewriter, loc, indices, at);
  OpFoldResult zero = rewriter.getIndexAttr(0), one = rewriter.getIndexAttr(1);
  auto srcType = cast<RankedTensorType>(src.getType());
  int64_t rank = srcType.getRank();
  SmallVector<OpFoldResult> from(rank, zero), into(rank, zero), sizes, destSizes;
  from[0] = rowIdx;
  into[0] = at;
  if (slice) {
    llvm::SmallBitVector droppedDims = slice.getDroppedDims();
    from = getAsOpFoldResult(sourceIndices(rewriter, loc, slice, from));
    sizes = slice.getMixedSizes();
    sizes[droppedDims.find_first_unset()] = one;
    for (auto [dim, size] : llvm::enumerate(sizes))
      if (!droppedDims.test(dim))
        destSizes.push_back(size);
    src = slice.getSource();
  } else {
    sizes = windowSizes(rewriter, loc, src, 0, one);
    destSizes = sizes;
  }
  auto type = tensor::ExtractSliceOp::inferResultType(srcType, destSizes);
  Value row = readSlice(rewriter, loc, src, type, from, sizes);
  auto updated = tensor::InsertSliceOp::create(
      rewriter, loc, row, rowLoop.getRegionIterArg(0), into, destSizes, SmallVector<OpFoldResult>(rank, one));
  scf::YieldOp::create(rewriter, loc, updated.getResult());
  rewriter.replaceOp(gather, rowLoop);
}

void placeRead(const FlashReadPlan &read) {
  IRRewriter builder(read.anchor);
  Location loc = read.readers.front()->getLoc();
  auto slice = dyn_cast<tensor::ExtractSliceOp>(read.readers.front());
  if (slice && read.readers.size() == 1 && slice.getMixedOffsets() == read.offsets &&
      slice.getMixedSizes() == read.sizes) {
    builder.replaceOp(slice, readSlice(builder, loc, read.src, slice.getType(), read.offsets, read.sizes));
    return;
  }
  auto type = tensor::ExtractSliceOp::inferResultType(cast<RankedTensorType>(read.src.getType()), read.sizes);
  Value dest = readSlice(builder, loc, read.src, type, read.offsets, read.sizes);
  AffineExpr d0, d1;
  bindDims(builder.getContext(), d0, d1);
  for (Operation *reader : read.readers) {
    builder.setInsertionPoint(reader);
    auto elem = dyn_cast<tensor::ExtractOp>(reader);
    auto slice = dyn_cast<tensor::ExtractSliceOp>(reader);
    auto offsets = elem ? getAsOpFoldResult(elem.getIndices()) : slice.getMixedOffsets();
    for (auto [offset, start] : llvm::zip_equal(offsets, read.offsets))
      offset = affine::makeComposedFoldedAffineApply(builder, reader->getLoc(), d0 - d1, {offset, start});
    if (elem) {
      elem.getTensorMutable().assign(dest);
      elem.getIndicesMutable().assign(getValueOrCreateConstantIndexOp(builder, elem.getLoc(), offsets));
      continue;
    }
    builder.replaceOpWithNewOp<tensor::ExtractSliceOp>(
        slice, slice.getType(), dest, offsets, slice.getMixedSizes(), slice.getMixedStrides());
  }
}

bool needsTransfer(OpOperand &use) {
  Value src = use.get();
  if (!inFlash(src))
    return false;
  Operation *op = use.getOwner();
  if (auto stream = dyn_cast<StreamOp>(op); stream && &use == &stream.getSourceMutable())
    return false;
  // Slice users share the SLM view produced at the slice.
  auto through = [](Operation *def) { return !isa<tensor::ExtractSliceOp>(def); };
  if (!entryArgOf(viewRoot(src, through)))
    return false;
  if (auto slice = dyn_cast<tensor::ExtractSliceOp>(op))
    return llvm::none_of(slice->getUsers(), llvm::IsaPred<TransferOp>);
  Value view = viewResultOf(op, src);
  return !view || !inFlash(view);
}

std::vector<FlashReadPlan> placeInputs(func::FuncOp func) {
  DenseMap<std::pair<Value, Operation *>, Value> copies;
  std::vector<FlashReadPlan> reads;
  func.walk([&](Operation *user) {
    if (isa<tensor::DimOp, TransferOp, TieDimsOp>(user))
      return;
    for (OpOperand &use : user->getOpOperands()) {
      if (!needsTransfer(use))
        continue;
      Value src = use.get();
      auto slice = dyn_cast<tensor::ExtractSliceOp>(user);
      if (slice ? slice.hasUnitStride() : isa<tensor::ExtractOp>(user) && isGraphNode(user)) {
        auto range = accessedSlice(user);
        reads.push_back({{user}, src, llvm::to_vector(range->getMixedOffsets()),
                         llvm::to_vector(range->getMixedSizes()), user});
        continue;
      }

      Operation *anchor = src.getParentBlock()->findAncestorOpInBlock(*user);
      Value &copy = copies[{src, anchor}];
      if (!copy) {
        OpBuilder builder(anchor);
        copy = createTransferToEmpty(builder, user->getLoc(), src).getResult();
      }
      use.set(copy);
    }
  });
  return reads;
}

}

void StreamScheduler::placeTransfers() {
  foldSliceIntoExtract(func);
  auto selectRange = [&](ParameterKey key, int64_t limit) {
    int64_t range = std::min(overrides.get(key).value_or(0), limit);
    plan.parameters[key] = {range, limit};
    return range;
  };
  for (GatherOp gather : collectOps<GatherOp>(func)) {
    Value src = gather.getSource();
    if (auto cast = src.getDefiningOp<tensor::CastOp>())
      src = cast.getSource();
    auto slice = src.getDefiningOp<tensor::ExtractSliceOp>();
    if (slice && !slice.hasUnitStride())
      continue;
    std::optional<ComputeUnit> unit = placementOf(gather);
    if (!inFlash(slice ? slice.getSource() : src) || !unit || model.flashPath(unit).isDirect())
      continue;
    BlockArgument arg = entryArgOf(viewRoot(src));
    if (!arg || selectRange({arg, {gather}}, 1))
      continue;
    splitGatherIntoRowReads(gather, src, slice);
  }
  eraseDeadOps(func);

  Bytes pageBytes = model.flash().pageBytes;
  auto reads = placeInputs(func);
  if (reads.empty())
    return;
  DominanceInfo dominance;
  for (FlashReadPlan &read : reads) {
    read.fillGaps(pageBytes);
    read.hoist(pageBytes);
  }
  mergeReads(reads, pageBytes, dominance);
  bool widened = false;
  for (FlashReadPlan &read : reads) {
    auto loops = loopsWithin(read.anchor, read.src.getParentRegion()->getParentOp());
    if (loops.empty())
      continue;
    int64_t range = selectRange({entryArgOf(viewRoot(read.src)), read.readers}, loops.size());
    if (range) {
      read.widenOver(loops[range - 1], pageBytes);
      widened = true;
    }
  }
  if (widened)
    mergeReads(reads, pageBytes, dominance);
  for (const FlashReadPlan &read : reads)
    placeRead(read);
}
