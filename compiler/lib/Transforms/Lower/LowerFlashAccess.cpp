// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "FlashLowering.h"

#include "Analysis/BufferAccess.h"
#include "Analysis/FlashAccess.h"
#include "Analysis/SizeAnalysis.h"
#include "Epic/Passes.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/ViewLikeInterfaceUtils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Linalg/Utils/Utils.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"

namespace mlir {
namespace epic {
#define GEN_PASS_DEF_LOWERFLASHACCESS
#include "Epic/Passes.h.inc"
}
}

using namespace mlir;
using namespace mlir::epic;

static bool isOrderPreservingWholeView(Operation *user) {
  if (!isa<memref::CollapseShapeOp, memref::ExpandShapeOp, memref::CastOp>(user))
    return false;
  auto srcType = cast<MemRefType>(user->getOperand(0).getType());
  auto resultType = cast<MemRefType>(user->getResult(0).getType());
  return srcType.getLayout().isIdentity() && resultType.getLayout().isIdentity();
}

SlotRefOp mlir::epic::flashRootOf(Value buffer) {
  Value root = viewRoot(buffer, [](Operation *view) {
    return isa<memref::SubViewOp>(view) || isOrderPreservingWholeView(view);
  });
  auto ref = root.getDefiningOp<SlotRefOp>();
  SlotOp slot = ref ? ref.getSlotOp() : nullptr;
  return slot && slot.getMemorySpace() == MemorySpace::flash ? ref : nullptr;
}

namespace {

struct FlashRun {
  SlotRefOp source;
  Value start;
  Value len;
};

// A strided dimension contributes one element per run. A partial unit-stride
// dimension may be included, but prevents coalescing the next outer dimension.
int64_t firstRunDim(ArrayRef<OpFoldResult> sizes, ArrayRef<OpFoldResult> strides, Value src) {
  for (int64_t dim = int64_t(sizes.size()) - 1; dim >= 0; --dim) {
    if (!isConstantIntValue(strides[dim], 1) && !isConstantIntValue(sizes[dim], 1))
      return dim + 1;
    if (dim && !isDimSizeOf(sizes[dim], src, dim))
      return dim;
  }
  return 0;
}

template <typename OpTy>
OpFoldResult foldBinary(OpBuilder &builder, Location loc, OpFoldResult lhs, OpFoldResult rhs) {
  if (isa<Attribute>(lhs))
    std::swap(lhs, rhs);
  return getAsOpFoldResult(builder.createOrFold<OpTy>(loc, getValueOrCreateConstantIndexOp(builder, loc, lhs),
                                                      getValueOrCreateConstantIndexOp(builder, loc, rhs)));
}

// Keep the page dimension until the consumer needs a byte view. Bounding or
// hoisting the allocation then always reserves a whole number of pages.
Value pageBuffer(OpBuilder &b, Location loc, Value count, int64_t pageBytes, bool readOnly = true) {
  auto pages = getConstantIntValue(count);
  auto type = memRefIn({pages.value_or(ShapedType::kDynamic), pageBytes}, b.getI8Type(), MemorySpace::slm);
  auto alloc = memref::AllocOp::create(b, loc, type, pages ? ValueRange{} : ValueRange{count},
                                      b.getI64IntegerAttr(pageBytes));
  if (readOnly)
    alloc->setAttr("epic.ftl_pages", b.getUnitAttr());
  return memref::CollapseShapeOp::create(b, loc, alloc, ArrayRef<ReassociationIndices>{{0, 1}});
}

// Bound each tile dimension before flattening. A product of dynamic sizes
// need not have an affine bound even when both factors do.
Value pageCount(OpBuilder &b, Location loc, FlashRun run, Value dest, int64_t page, bool pipeline) {
  auto count = [&](OpBuilder &at, Value length) {
    auto index = [&](int64_t n) { return arith::ConstantIndexOp::create(at, loc, n); };
    if (int64_t inset = maxPageInset(run.start, page))
      length = at.createOrFold<arith::AddIOp>(loc, length, index(inset));
    return at.createOrFold<arith::CeilDivSIOp>(loc, length, index(page));
  };
  auto loop = dyn_cast<scf::ForOp>(b.getInsertionBlock()->getParentOp());
  if (!pipeline || !loop || getConstantIntValue(run.len))
    return count(b, run.len);
  OpBuilder before(loop);
  auto type = cast<MemRefType>(dest.getType());
  int64_t fixed = unitBytes(type) / elemByteWidth(type.getElementType());
  Value length = arith::ConstantIndexOp::create(before, loc, fixed);
  for (Value size : dynamicDimValues(b, loc, dest)) {
    auto bound = boundOutside(size, loop);
    if (failed(bound))
      return count(b, run.len);
    Value dim = getValueOrCreateConstantIndexOp(before, loc, bound->materialize(before, loc));
    length = before.createOrFold<arith::MulIOp>(loc, length, dim);
  }
  return count(before, length);
}

Value issueRead(OpBuilder &b, Location loc, FlashRun run, Value buffer,
                IntegerAttr depth, bool singlePage = false) {
  auto read = FlashReadOp::create(b, loc, run.source.getSlotAttr(), run.source, run.start, run.len,
                                  buffer, depth, IntegerAttr());
  Type view = singlePage ? memRefIn({ShapedType::kDynamic}, b.getI8Type(), MemorySpace::slm) : Type();
  auto wait = FlashWaitOp::create(b, loc, view, read.getToken());
  return singlePage ? wait.getPage() : buffer;
}

bool canReuseDest(TransferOp transfer, Value dest) {
  auto alloc = dest.getDefiningOp<memref::AllocOp>();
  if (!alloc || !alloc.getType().getLayout().isIdentity() || alloc->getBlock() != transfer->getBlock())
    return false;
  for (Operation *user : dest.getUsers()) {
    Operation *top = transfer->getBlock()->findAncestorOpInBlock(*user);
    if (!top || (top != transfer && top->isBeforeInBlock(transfer)))
      return false;
  }
  return true;
}

void consumePages(OpBuilder &b, TransferOp transfer, FlashRun run, Value buffer, Value dest,
                  Value pageElems, bool reuseDest = false) {
  Location loc = transfer.getLoc();
  auto type = cast<MemRefType>(dest.getType());
  Value inset = b.createOrFold<arith::RemUIOp>(loc, run.start, pageElems);
  Value shift = b.createOrFold<arith::MulIOp>(
      loc, inset, arith::ConstantIndexOp::create(b, loc, elemByteWidth(type.getElementType())));
  auto viewType = memRefIn(type.getShape(), type.getElementType(), MemorySpace::slm);
  Value view = memref::ViewOp::create(b, loc, viewType, buffer, shift, dynamicDimValues(b, loc, dest));
  if (reuseDest)
    dest.replaceAllUsesExcept(view, transfer);
  else
    createCopy(b, loc, view, dest);
}

LogicalResult lowerMasked(TransferOp transfer, SlotRefOp source, Value firstRow, Value rows,
                          const CsdModel &model) {
  Value dest = transfer.getDest();
  FailureOr<PageGeometry> geometry = pageGeometryOf(model, cast<MemRefType>(transfer.getSource().getType()));
  if (failed(geometry))
    return transfer.emitOpError("masked flash reads require a whole number of rows per page");
  Location loc = transfer.getLoc();
  ImplicitLocOpBuilder builder(loc, transfer);
  Value rowElems = arith::ConstantIndexOp::create(builder, geometry->rowElems);
  Value rowsPerPage = arith::ConstantIndexOp::create(builder, geometry->rowsPerPage);
  Value endRow = arith::AddIOp::create(builder, firstRow, rows);
  Value endPage = arith::CeilDivSIOp::create(builder, endRow, rowsPerPage);
  Value firstPage = arith::FloorDivSIOp::create(builder, firstRow, rowsPerPage);
  auto pages = scf::ForOp::create(builder, firstPage, endPage, arith::ConstantIndexOp::create(builder, 1));
  builder.setInsertionPointToStart(pages.getBody());
  Value pageBegin = arith::MulIOp::create(builder, pages.getInductionVar(), rowsPerPage);
  Value pageFirstRow = arith::MaxSIOp::create(builder, pageBegin, firstRow);
  Value pageEndRow = arith::MinSIOp::create(
      builder, arith::AddIOp::create(builder, pageBegin, rowsPerPage), endRow);
  Value lower = arith::SubIOp::create(builder, pageFirstRow, firstRow);
  Value upper = arith::SubIOp::create(builder, pageEndRow, firstRow);
  Value pageElems = arith::ConstantIndexOp::create(builder, geometry->pageElems);
  Value buffer = pageBuffer(builder, loc, arith::ConstantIndexOp::create(builder, 1), model.flash().pageBytes);
  auto guarded = selectionGuard(builder, loc, transfer.getMask(), lower, upper,
                                source.getSlotAttr(), geometry->rowsPerPage);
  builder.setInsertionPoint(guarded);
  Value numPageRows = arith::SubIOp::create(builder, pageEndRow, pageFirstRow);
  Value pageView = sliceAlongDim(builder, loc, dest, 0, lower, numPageRows);
  Value firstOffset = arith::MulIOp::create(builder, pageFirstRow, rowElems);
  Value length = arith::MulIOp::create(builder, numPageRows, rowElems);
  FlashRun part{source, firstOffset, length};
  builder.setInsertionPointToStart(guarded.thenBlock());
  issueRead(builder, loc, part, buffer, transfer.getPrefetchDepthAttr());
  builder.setInsertionPointAfter(guarded);
  auto extract = scf::IfOp::create(builder, guarded.getCondition(), false);
  builder.setInsertionPointToStart(extract.thenBlock());
  consumePages(builder, transfer, part, buffer, pageView, pageElems);
  return success();
}

void lowerRun(OpBuilder &builder, TransferOp transfer, FlashRun run, Value dest, const CsdModel &model) {
  Location loc = transfer.getLoc();
  IntegerAttr prefetchDepth = transfer.getPrefetchDepthAttr();
  bool severalRuns = dest != transfer.getDest();
  if (!prefetchDepth && severalRuns)
    prefetchDepth = builder.getI64IntegerAttr(model.flash().ftlPrefetchDepth());
  int64_t page = pageElemsOf(model, cast<MemRefType>(dest.getType()).getElementType());
  Value count = pageCount(builder, loc, run, dest, page, bool(prefetchDepth));
  bool reuseDest = canReuseDest(transfer, dest);
  bool readOnly = !reuseDest || llvm::none_of(aliasUses(dest), [&](OpOperand *use) {
    return use->getOwner() != transfer && accessOf(*use).writes;
  });
  Value buffer = pageBuffer(builder, loc, count, model.flash().pageBytes, readOnly);
  buffer = issueRead(builder, loc, run, buffer, prefetchDepth, readOnly && isConstantIntValue(count, 1));
  Value pageElems = arith::ConstantIndexOp::create(builder, loc, page);
  consumePages(builder, transfer, run, buffer, dest, pageElems, reuseDest);
}

LogicalResult lowerTransfer(TransferOp transfer, const CsdModel &model) {
  OpBuilder builder(transfer);
  Value src = stripCastsAndTies(transfer.getSource()), dest = transfer.getDest();
  Location loc = transfer.getLoc();

  linalg::SliceParameters slice;
  auto destDims = llvm::to_vector(llvm::seq<int64_t>(cast<MemRefType>(dest.getType()).getRank()));
  while (auto view = src.getDefiningOp<memref::SubViewOp>()) {
    auto dropped = view.getDroppedDims();
    if (transfer.getMask() && dropped.find_first() == 0)
      return transfer.emitOpError("masked flash reads must preserve the row dimension");
    for (unsigned dim : dropped.set_bits())
      destDims.insert(destDims.begin() + dim, -1);
    if (slice.sizes.empty()) {
      slice = {view.getMixedOffsets(), view.getMixedSizes(), view.getMixedStrides()};
    } else {
      linalg::SliceParameters merged;
      if (failed(affine::mergeOffsetsSizesAndStrides(
              builder, loc, view.getMixedOffsets(), view.getMixedSizes(), view.getMixedStrides(),
              dropped, slice.offsets, slice.sizes, slice.strides, merged.offsets,
              merged.sizes, merged.strides)))
        return transfer.emitOpError("cannot compose flash subviews");
      slice = std::move(merged);
    }
    src = stripCastsAndTies(view.getSource());
  }
  SlotRefOp source = flashRootOf(src);
  if (!source)
    return transfer.emitOpError("reads flash through a source that is not backed by a flash slot; only "
                                "slices and order-preserving whole views are followed to the slot");

  auto &[offsets, sizes, strides] = slice;
  int64_t split = firstRunDim(sizes, strides, src);
  if (offsets.empty())
    sizes = memref::getMixedSizes(builder, loc, src);
  auto index = [&](OpFoldResult v) { return getValueOrCreateConstantIndexOp(builder, loc, v); };
  if (transfer.getMask()) {
    if (split || sizes.empty())
      return transfer.emitOpError("masked flash reads require a contiguous range of rows");
    Value first = index(offsets.empty() ? builder.getIndexAttr(0) : offsets.front());
    return lowerMasked(transfer, source, first, index(sizes.front()), model);
  }

  OpFoldResult one = builder.getIndexAttr(1);
  for (int64_t dim = 0; dim < split; ++dim) {
    if (destDims[dim] < 0 || isConstantIntValue(sizes[dim], 1))
      continue;
    auto dimLoop = scf::ForOp::create(builder, loc, index(builder.getIndexAttr(0)), index(sizes[dim]),
                                      index(one));
    builder.setInsertionPointToStart(dimLoop.getBody());
    OpFoldResult dimIdx = dimLoop.getInductionVar();
    auto step = foldBinary<arith::MulIOp>(builder, loc, dimIdx, strides[dim]);
    offsets[dim] = foldBinary<arith::AddIOp>(builder, loc, offsets[dim], step);
    sizes[dim] = one;
    dest = sliceAlongDim(builder, loc, dest, destDims[dim], dimIdx, one);
  }

  OpFoldResult offset = builder.getIndexAttr(0), stride = one;
  for (int64_t dim = int64_t(offsets.size()) - 1; dim >= 0; --dim) {
    auto delta = foldBinary<arith::MulIOp>(builder, loc, offsets[dim], stride);
    offset = foldBinary<arith::AddIOp>(builder, loc, delta, offset);
    if (dim)
      stride = foldBinary<arith::MulIOp>(builder, loc, stride, memref::getMixedSize(builder, loc, src, dim));
  }
  OpFoldResult length = one;
  for (OpFoldResult size : sizes)
    length = foldBinary<arith::MulIOp>(builder, loc, length, size);
  FlashRun run{source, index(offset), index(length)};
  lowerRun(builder, transfer, run, dest, model);
  return success();
}

struct LowerFlashAccessPass : public epic::impl::LowerFlashAccessBase<LowerFlashAccessPass> {
  void runOnOperation() override {
    const CsdModel &model = csdModel(&getContext());
    for (ProgramOp program : getOperation().getOps<ProgramOp>()) {
      for (TransferOp transfer : collectOps<TransferOp>(program)) {
        if (failed(lowerTransfer(transfer, model)))
          return signalPassFailure();
        transfer.erase();
      }
      if (failed(pipelineReads(program)))
        return signalPassFailure();
    }
  }
};

}

scf::IfOp mlir::epic::selectionGuard(OpBuilder &builder, Location loc, Value mask, Value lower, Value upper,
                                     FlatSymbolRefAttr slot, int64_t rowsPerPage) {
  auto scan = scf::ForOp::create(builder, loc, lower, upper, arith::ConstantIndexOp::create(builder, loc, 1),
                                 ValueRange{arith::ConstantIntOp::create(builder, loc, 0, 1)});
  {
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(scan.getBody());
    Value flag = memref::LoadOp::create(builder, loc, mask, ValueRange{scan.getInductionVar()});
    scf::YieldOp::create(
        builder, loc, ValueRange{arith::OrIOp::create(builder, loc, scan.getRegionIterArg(0), flag)});
  }
  Value selected = CondPageSelectedOp::create(builder, loc, scan.getResult(0),
                                              rowsPerPage, slot.getValue());
  return scf::IfOp::create(builder, loc, selected, false);
}
