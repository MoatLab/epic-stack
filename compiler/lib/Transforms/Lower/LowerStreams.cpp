// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "FlashLowering.h"
#include "TaskBuffers.h"

#include "Analysis/CandidateDiagnostics.h"
#include "Analysis/DefUse.h"
#include "Analysis/FlashAccess.h"
#include "Analysis/StreamMemory.h"

#include "Epic/Passes.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/Utils/MemRefUtils.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/Support/MathExtras.h"

namespace mlir {
namespace epic {
#define GEN_PASS_DEF_LOWERSTREAMS
#include "Epic/Passes.h.inc"
}
}

using namespace mlir;
using namespace mlir::epic;

namespace {

bool isNonBufferValue(Value init) { return !isa<MemRefType>(init.getType()); }

class StreamLowerer {
public:
  explicit StreamLowerer(StreamOp stream)
      : stream(stream), model(csdModel(stream.getContext())), builder(stream.getLoc(), stream),
        loc(stream.getLoc()), numWorkers(*stream.getNumWorkers()),
        isKernel(stream.getKernel()), bodySpace(stream.iterSpace(model)),
        outerWorker(stream.enclosingWorkerStream()) {}

  LogicalResult lower();

private:
  scf::ForallOp beginWorkers(int64_t count) {
    ArrayAttr mapping = builder.getArrayAttr({WorkerAttr::get(builder.getContext())});
    auto loop = scf::ForallOp::create(builder, ArrayRef<OpFoldResult>{builder.getIndexAttr(count)},
                                      ValueRange(), mapping);
    builder.setInsertionPointToStart(loop.getBody());
    return loop;
  }

  Value index(int64_t value) { return arith::ConstantIndexOp::create(builder, value); }
  Value subviewAlongDim(Value buffer, int64_t dim, Value offset, Value length, Type type = nullptr);
  SmallVector<Value> inlineRegion(Region &region, ValueRange args);
  Value seedReduction(unsigned pos, Value worker);
  Value partialRow(unsigned pos, Value worker);
  void storeWorkerValue(Value value, Value buffer, Value worker);
  void mergePartials();
  void mergePositions(ArrayRef<Value> targets, ArrayRef<unsigned> positions);
  Value iterLen(Value start, Value maxLen, Value wholeLen);

  struct TileSource {
    Value start, length, dest, mask;
  };
  LogicalResult buildIterBody(scf::ForOp iterLoop, TileSource tile, ArrayRef<Value> seeds);

  LoopBounds workerBounds(Value worker);
  TileSource viewTile(scf::ForOp iterLoop);

  class ChannelReader;

  bool isBodyResident(Value view);
  void storeResults(Value worker, Value packStart, ResultRange results);

  StreamOp stream;
  const CsdModel &model;
  ImplicitLocOpBuilder builder;
  Location loc;
  int64_t numWorkers;
  bool isKernel;
  MemorySpace bodySpace;
  StreamOp outerWorker;
  SmallVector<Value> workerPartials, packed;
  Value packStarts, packCounts;
  scf::ForallOp workerLoop;

  Value wholeLen, chunk, numIterations;
};

Value StreamLowerer::subviewAlongDim(Value buffer, int64_t dim, Value offset, Value length, Type type) {
  Value view = sliceAlongDim(builder, loc, buffer, dim, getAsOpFoldResult(offset), getAsOpFoldResult(length));
  if (!type || view.getType() == type)
    return view;
  return memref::CastOp::create(builder, type, view);
}

SmallVector<Value> StreamLowerer::inlineRegion(Region &region, ValueRange args) {
  Block &block = region.front();
  for (auto [arg, value] : llvm::zip_equal(block.getArguments(), args))
    arg.replaceAllUsesWith(value);
  Operation *terminator = block.getTerminator();
  SmallVector<Value> yielded(terminator->getOperands());
  terminator->erase();
  if (bodySpace != kTaskSpace) {
    auto space = MemorySpaceAttr::get(stream.getContext(), bodySpace);
    block.walk([&](memref::AllocOp alloc) { propagateMemSpace(alloc, space); });
  }
  builder.getInsertionBlock()->getOperations().splice(builder.getInsertionPoint(), block.getOperations());
  return yielded;
}

static Value rowView(ImplicitLocOpBuilder &builder, Value buffer, OpFoldResult row,
                     ArrayRef<OpFoldResult> rowSizes, ArrayRef<int64_t> rowShape) {
  auto type = cast<MemRefType>(buffer.getType());
  SmallVector<OpFoldResult> offsets(type.getRank(), builder.getIndexAttr(0));
  offsets[0] = row;
  SmallVector<OpFoldResult> sizes{builder.getIndexAttr(1)};
  llvm::append_range(sizes, rowSizes);
  SmallVector<OpFoldResult> strides(type.getRank(), builder.getIndexAttr(1));
  auto viewType = cast<MemRefType>(
      memref::SubViewOp::inferRankReducedResultType(rowShape, type, offsets, sizes, strides));
  return memref::SubViewOp::create(builder, viewType, buffer, offsets, sizes, strides);
}

Value StreamLowerer::partialRow(unsigned pos, Value worker) {
  Value init = stream.getIterInits()[pos];
  auto partialType = cast<MemRefType>(workerPartials[pos].getType());
  SmallVector<OpFoldResult> sizes =
      getAsOpFoldResult(dimValues(builder, loc, init, partialType.getRank() - 1));
  return rowView(builder, workerPartials[pos], worker, sizes, partialType.getShape().drop_front());
}

Value StreamLowerer::seedReduction(unsigned pos, Value worker) {
  Value init = stream.getIterInits()[pos];
  auto type = dyn_cast<MemRefType>(init.getType());
  if (!workerLoop || (type && type.getRank() > 0 && numWorkers == 1))
    return init;

  Type elem = getElementTypeOrSelf(init);
  {
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPoint(workerLoop);
    SmallVector<int64_t> shape{numWorkers};
    SmallVector<Value> dynamic;
    if (type) {
      llvm::append_range(shape, type.getShape());
      dynamic = dynamicDimValues(builder, loc, init);
    }
    workerPartials[pos] = memref::AllocOp::create(builder, memRefIn(shape, elem, kTaskSpace), dynamic);
  }
  auto kind = cast<arith::AtomicRMWKindAttr>(stream.getCombine()[pos]);
  Value identity = arith::getIdentityValue(kind.getValue(), elem, builder, loc);
  if (!type)
    return identity;
  Value view = partialRow(pos, worker);
  linalg::FillOp::create(builder, identity, view);
  Type argType = stream.getIterArgs()[pos].getType();
  if (view.getType() == argType)
    return view;
  return memref::CastOp::create(builder, withSpaceOf(argType, view), view);
}

void StreamLowerer::storeWorkerValue(Value value, Value buffer, Value worker) {
  MemorySpace space = isKernel ? bodySpace : kTaskSpace;
  Value dest;
  if (memSpaceOf(buffer.getType()) != space) {
    dest = worker ? sliceAlongDim(builder, loc, buffer, 0, worker, builder.getIndexAttr(1)) : buffer;
    buffer = allocPromotedView(builder, loc, dest, space);
    if (worker)
      worker = index(0);
  }
  memref::StoreOp::create(builder, value, buffer, worker ? ValueRange{worker} : ValueRange{});
  if (dest)
    memref::CopyOp::create(builder, buffer, dest);
}

void combinePartial(OpBuilder &builder, Location loc, arith::AtomicRMWKind combineKind,
                    Value accumulator, Value partial) {
  auto type = cast<MemRefType>(accumulator.getType());
  if (type.getRank() == 0) {
    Value folded = memref::LoadOp::create(builder, loc, accumulator);
    Value next = memref::LoadOp::create(builder, loc, partial);
    Value merged = arith::getReductionOp(combineKind, builder, loc, folded, next);
    memref::StoreOp::create(builder, loc, merged, accumulator);
    return;
  }
  AffineMap identity = builder.getMultiDimIdentityMap(type.getRank());
  SmallVector<utils::IteratorType> parallelIters(type.getRank(), utils::IteratorType::parallel);
  linalg::GenericOp::create(
      builder, loc, TypeRange(), ValueRange{partial}, ValueRange{accumulator},
      ArrayRef<AffineMap>{identity, identity}, parallelIters,
      [&](OpBuilder &payload, Location payloadLoc, ValueRange args) {
        Value partialElem = args[0];
        Value accumulatorElem = args[1];
        linalg::YieldOp::create(
            payload, payloadLoc,
            arith::getReductionOp(combineKind, payload, payloadLoc, accumulatorElem, partialElem));
      });
}

void StreamLowerer::mergePositions(ArrayRef<Value> targets, ArrayRef<unsigned> positions) {
  if (positions.empty())
    return;
  auto merge = scf::ForOp::create(builder, index(0), index(numWorkers), index(1));
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(merge.getBody());
  for (unsigned pos : positions) {
    arith::AtomicRMWKind kind = cast<arith::AtomicRMWKindAttr>(stream.getCombine()[pos]).getValue();
    combinePartial(builder, loc, kind, targets[pos], partialRow(pos, merge.getInductionVar()));
  }
}

void StreamLowerer::mergePartials() {
  SmallVector<Value> targets;
  SmallVector<unsigned> scalarPositions, shapedPositions;
  for (auto [pos, init] : llvm::enumerate(stream.getIterInits())) {
    Value target = init;
    if (isNonBufferValue(init)) {
      target = memref::AllocOp::create(builder, memRefIn({}, init.getType(), kTaskSpace));
      memref::StoreOp::create(builder, init, target);
    }
    targets.push_back(target);
    if (!workerPartials[pos])
      continue;
    if (cast<MemRefType>(target.getType()).getRank() == 0)
      scalarPositions.push_back(pos);
    else
      shapedPositions.push_back(pos);
  }
  mergePositions(targets, scalarPositions);
  if (!shapedPositions.empty()) {
    OpBuilder::InsertionGuard guard(builder);
    if (isKernel)
      beginWorkers(1);
    mergePositions(targets, shapedPositions);
  }
  for (auto [init, target] : llvm::zip(stream.getIterInitsMutable(), targets))
    if (isNonBufferValue(init.get()))
      stream.tieOf(init).result().replaceAllUsesWith(memref::LoadOp::create(builder, target));
}

bool StreamLowerer::isBodyResident(Value view) {
  if (memSpaceOf(view.getType()) == bodySpace)
    return true;
  auto alloc = viewRoot(view).getDefiningOp<memref::AllocOp>();
  return bodySpace != kTaskSpace && outerWorker && alloc && outerWorker->isProperAncestor(alloc);
}

LogicalResult StreamLowerer::buildIterBody(scf::ForOp iterLoop, TileSource tile, ArrayRef<Value> seeds) {
  OpBuilder::InsertionGuard guard(builder);
  int64_t dim = stream.getDim();
  Type tileType = stream.getTile().getType();
  auto &[start, length, dest, mask] = tile;
  Value tiled = dest;
  if (stream.getRead() != StreamRead::transfer && !isBodyResident(dest) && hasDataUsers(stream.getTile())) {
    tiled = allocPromotedView(builder, loc, dest, bodySpace);
    auto dma = dyn_cast<DmaStartOp>(createCopy(builder, loc, dest, tiled));
    if (dma && !stream.isChannelPartitioned() && dma.getLocalUnit() == placementOf(dma)) {
      auto rows = constantBound(presburger::BoundType::UB, wholeLen);
      bool canOverlap = !rows || llvm::divideCeil(*rows, numWorkers) > *stream.getChunk();
      dma.setPrefetchDepth(stream.getPrefetchDepth().value_or(canOverlap));
      dma.setNumBuffersAttr(stream.getNumBuffersAttr());
    }
  } else if (!stream.isChannelPartitioned() && stream.getPrefetchDepth().value_or(0)) {
    return emitOutcome(stream, Outcome::infeasible)
           << "states prefetch_depth(" << *stream.getPrefetchDepth()
           << "), and builds no copy of its tile to issue it";
  }

  Value tileStart = index(0), tileLen = length;
  ValueRange carried = iterLoop.getRegionIterArgs();
  scf::ForOp logicalLoop;
  if (std::optional<uint64_t> len = stream.getLogicalLen(); len && *len < *stream.getChunk()) {
    Value step = index(*len);
    logicalLoop = scf::ForOp::create(builder, index(0), length, step, carried);
    if (carried.empty())
      logicalLoop.getBody()->getTerminator()->erase();
    builder.setInsertionPointToStart(logicalLoop.getBody());
    tileStart = logicalLoop.getInductionVar();
    tileLen = iterLen(tileStart, step, length);
    start = arith::AddIOp::create(builder, start, tileStart);
    carried = logicalLoop.getRegionIterArgs();
  }

  Value window = tiled;
  if (logicalLoop || stream.isChannelPartitioned())
    window = subviewAlongDim(tiled, dim, tileStart, tileLen, withSpaceOf(tileType, tiled));
  SmallVector<Value> args{start, window};
  for (auto [buffer, axis, arg] :
       llvm::zip(stream.getWindows(), stream.getWindowDims(), stream.getWindowArgs()))
    args.push_back(subviewAlongDim(buffer, axis, start, tileLen, arg.getType()));
  auto scalar = carried.begin();
  for (Value seed : seeds)
    args.push_back(isNonBufferValue(seed) ? *scalar++ : seed);
  Value packOffset = packed.empty() ? Value() : carried.back();
  SmallVector<std::pair<Value, Value>, 2> packCopies;
  for (auto [pack, arg] : llvm::zip_equal(packed, stream.getPackArgs())) {
    if (isBodyResident(pack)) {
      args.push_back(subviewAlongDim(pack, 0, packOffset, tileLen, arg.getType()));
    } else {
      auto type = memRefIn({ShapedType::kDynamic}, getElementTypeOrSelf(pack), bodySpace);
      Value local = memref::AllocOp::create(builder, type, ValueRange{tileLen});
      args.push_back(local);
      packCopies.emplace_back(local, pack);
    }
  }
  if (mask)
    args.push_back(mask);
  SmallVector<Value> bodyYields = inlineRegion(stream.getRegion(), args);
  if (tiled != dest)
    propagateMemSpace(tiled);
  for (auto [local, pack] : packCopies) {
    Value count = bodyYields.back();
    Value dest = subviewAlongDim(pack, 0, packOffset, count);
    Value live = subviewAlongDim(local, 0, index(0), count);
    auto dma = dyn_cast<DmaStartOp>(createCopy(builder, loc, live, dest));
    if (dma && dma.getLocalUnit() == placementOf(dma))
      dma.getSelectedFromMutable().assign(tileLen);
  }
  if (packOffset)
    bodyYields.back() = arith::AddIOp::create(builder, packOffset, bodyYields.back());
  scf::YieldOp::create(builder, bodyYields);
  if (logicalLoop) {
    builder.setInsertionPointAfter(logicalLoop);
    scf::YieldOp::create(builder, logicalLoop.getResults());
  }
  if (mask)
    propagateMemSpace(mask);
  return success();
}

class StreamLowerer::ChannelReader {
public:
  ChannelReader(StreamLowerer &lowerer, PageGeometry geometry);

  LoopBounds segmentBounds(Value worker);
  void writePackStarts();
  Value packStartOf(Value worker);
  TileSource readTile(scf::ForOp iterLoop, scf::ForOp window);

private:
  Value allocateTable(Type type);
  Value fillFromRows(Type type, Value order, function_ref<Value(Value)> rowToValue);
  Value workerSlice(OpBuilder &alloc, Value table, Value first, MemRefType type, Value count = {});
  Value maskRow(Value masks, Value entry, Value length);
  void fillPageMasks(Value ordinals, Value first, Value last, Value masks, Value spanMask);
  Value allocDest(int64_t rows);
  void readPage(Value addrs, Value pageIdx, Value inPageOffset, Value length, Value dest);

  StreamLowerer &lowerer;
  ImplicitLocOpBuilder &builder;
  Location loc;
  StreamOp stream;
  FlatSymbolRefAttr slot;
  PageGeometry geometry;
  ChannelReaderBuffers buffers;
  Value numEntries, rowsPerPage, pageElems, wholeLen;
  Value rowsInPage;
  PpnPartitionOp partition;
};

StreamLowerer::ChannelReader::ChannelReader(StreamLowerer &lowerer, PageGeometry geometry)
    : lowerer(lowerer), builder(lowerer.builder), loc(lowerer.loc), stream(lowerer.stream),
      geometry(geometry), buffers(stream, geometry, *stream.getNumEntries(), lowerer.bodySpace) {
  MLIRContext *ctx = stream.getContext();
  Value src = stream.getSource();
  slot = flashRootOf(src).getSlotAttr();
  OpBuilder::InsertionGuard guard(builder);
  Operation *loop = stream.getRows() ? nullptr : outermostInvariantLoop(stream, src);
  builder.setInsertionPoint(loop ? loop : stream.getOperation());
  rowsPerPage = lowerer.index(geometry.rowsPerPage);
  pageElems = lowerer.index(geometry.pageElems);
  Value lpn;
  if (stream.getRows()) {
    numEntries = dimValue(builder, loc, stream.getRows(), 0);
    lpn = fillFromRows(tableElemType<epic_lpn_t>(ctx), Value(), [&](Value row) {
      return arith::FloorDivSIOp::create(builder, row, rowsPerPage);
    });
  } else {
    wholeLen = dimValue(builder, loc, src, 0);
    numEntries = arith::CeilDivSIOp::create(builder, wholeLen, rowsPerPage);
  }
  Type address = tableElemType<epic_ppa_t>(ctx);
  Type ordinal = tableElemType<epic_ordinal_t>(ctx);
  Value phys = allocateTable(address);
  PpnTranslateOp::create(builder, src, lowerer.index(0), lpn, phys);
  Value pageOrdinals = allocateTable(ordinal);
  Value pageAddrs = allocateTable(address);
  Value workerStarts = memref::AllocOp::create(
      builder, memRefIn({PpnPartitionOp::numStarts(lowerer.numWorkers)}, ordinal, MemorySpace::slm));
  partition = PpnPartitionOp::create(builder, phys, pageOrdinals, pageAddrs, workerStarts);
  if (stream.getRows())
    rowsInPage = fillFromRows(ordinal, pageOrdinals, [&](Value row) {
      return affine::AffineApplyOp::create(
          builder, AffineMap::get(1, 0, builder.getAffineDimExpr(0) % geometry.rowsPerPage), row);
    });
}

Value StreamLowerer::ChannelReader::allocateTable(Type type) {
  auto table = memRefIn({ShapedType::kDynamic}, type, MemorySpace::slm);
  return memref::AllocOp::create(builder, table, ValueRange{numEntries});
}

Value StreamLowerer::ChannelReader::fillFromRows(
    Type type, Value order, function_ref<Value(Value)> rowToValue) {
  Value filled = allocateTable(type);
  auto fill = scf::ForOp::create(builder, lowerer.index(0), numEntries, lowerer.index(1));
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(fill.getBody());
  Value pos = fill.getInductionVar();
  Value rowIdx = order ? loadIdx(builder, loc, order, pos) : pos;
  Value row = loadIdx(builder, loc, stream.getRows(), rowIdx);
  memref::StoreOp::create(
      builder, arith::IndexCastOp::create(builder, type, rowToValue(row)), filled, ValueRange{pos});
  return filled;
}

void StreamLowerer::ChannelReader::writePackStarts() {
  OpBuilder::InsertionGuard guard(builder);
  Value zero = lowerer.index(0), one = lowerer.index(1);
  Value lastOrdinal = arith::SubIOp::create(builder, numEntries, one);
  Value shortBy =
      arith::SubIOp::create(builder, arith::MulIOp::create(builder, numEntries, rowsPerPage), wholeLen);
  auto packStartLoop =
      scf::ForOp::create(builder, zero, lowerer.index(lowerer.numWorkers), one, ValueRange{zero});
  builder.setInsertionPointToStart(packStartLoop.getBody());
  Value worker = packStartLoop.getInductionVar();
  Value start = packStartLoop.getRegionIterArg(0);
  memref::StoreOp::create(builder, start, lowerer.packStarts, worker);
  Value workerStarts = partition.getStarts();
  Value lower = loadIdx(builder, loc, workerStarts, worker);
  Value upper = loadIdx(builder, loc, workerStarts, arith::AddIOp::create(builder, worker, one).getResult());
  Value rows = arith::MulIOp::create(builder, arith::SubIOp::create(builder, upper, lower), rowsPerPage);
  Value notEmpty = arith::CmpIOp::create(builder, arith::CmpIPredicate::sgt, upper, lower);
  auto tail = [&](OpBuilder &at, Location loc) {
    Value last = arith::SubIOp::create(at, loc, upper, one);
    Value ordinal = loadIdx(at, loc, partition.getPermutation(), last);
    Value isLast = arith::CmpIOp::create(at, loc, arith::CmpIPredicate::eq, ordinal, lastOrdinal);
    scf::YieldOp::create(at, loc, arith::SelectOp::create(at, loc, isLast, shortBy, zero).getResult());
  };
  auto empty = [&](OpBuilder &at, Location loc) { scf::YieldOp::create(at, loc, zero); };
  Value padding = scf::IfOp::create(builder, notEmpty, tail, empty).getResult(0);
  rows = arith::SubIOp::create(builder, rows, padding);
  scf::YieldOp::create(builder, ValueRange{arith::AddIOp::create(builder, start, rows)});
}

Value StreamLowerer::ChannelReader::workerSlice(OpBuilder &alloc, Value table, Value first,
                                                MemRefType type, Value count) {
  Value length = count ? count : lowerer.index(type.getDimSize(0));
  Value slice = lowerer.subviewAlongDim(table, 0, first, length);
  if (lowerer.bodySpace == kTaskSpace)
    return slice;
  Value buffer = memref::AllocOp::create(alloc, loc, type);
  Value dest = count ? lowerer.subviewAlongDim(buffer, 0, lowerer.index(0), count) : buffer;
  memref::CopyOp::create(builder, slice, dest);
  return buffer;
}

LoopBounds StreamLowerer::ChannelReader::segmentBounds(Value worker) {
  Value workerStarts = partition.getStarts();
  Value bounds = workerSlice(builder, workerStarts, worker, buffers.segmentBounds);
  Value lower = loadIdx(builder, loc, bounds, lowerer.index(0));
  Value upper = loadIdx(builder, loc, bounds, lowerer.index(1));
  auto segment = WorkerSegmentOp::create(builder, lower, upper, workerStarts);
  return {segment.getBegin(), segment.getEnd(), lowerer.index(1)};
}

Value StreamLowerer::ChannelReader::packStartOf(Value worker) {
  Value start = workerSlice(builder, lowerer.packStarts, worker, buffers.packStart);
  return memref::LoadOp::create(builder, start, ValueRange{lowerer.index(0)});
}

StreamLowerer::TileSource StreamLowerer::ChannelReader::readTile(scf::ForOp iterLoop, scf::ForOp window) {
  Value ordinals, addrs, masks, rows, first = window.getInductionVar();
  {
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPoint(iterLoop);
    Value last = iterLoop.getUpperBound();
    Value count = arith::SubIOp::create(builder, last, first);
    OpBuilder beforeSegment(window);
    ordinals = workerSlice(beforeSegment, partition.getPermutation(), first, buffers.ordinalWindow, count);
    addrs = workerSlice(beforeSegment, partition.getGroupedPhys(), first, buffers.addrWindow, count);
    if (rowsInPage)
      rows = workerSlice(beforeSegment, rowsInPage, first, buffers.ordinalWindow, count);
    if (stream.isMasked()) {
      masks = memref::AllocOp::create(beforeSegment, loc, buffers.masks);
      Value spanMask;
      if (auto type = buffers.spanMaskType(stream, lowerer.model))
        spanMask = memref::AllocOp::create(beforeSegment, loc, type);
      fillPageMasks(ordinals, first, last, masks, spanMask);
    }
  }
  Value pageIdx = arith::SubIOp::create(builder, iterLoop.getInductionVar(), first);
  auto currentOrdinal = [&]() { return loadIdx(builder, loc, ordinals, pageIdx); };

  if (rows) {
    Value dest = allocDest(1);
    Value row = loadIdx(builder, loc, rows, pageIdx);
    Value rowElems = lowerer.index(geometry.rowElems);
    readPage(addrs, pageIdx, arith::MulIOp::create(builder, row, rowElems), rowElems, dest);
    return {currentOrdinal(), lowerer.index(1), dest, Value()};
  }

  Value dest = allocDest(geometry.rowsPerPage);
  Value pageStart = arith::MulIOp::create(builder, currentOrdinal(), rowsPerPage);
  Value length = lowerer.iterLen(pageStart, rowsPerPage, wholeLen);
  OpBuilder::InsertionGuard guard(builder);
  Value mask;
  if (masks) {
    mask = maskRow(masks, pageIdx, length);
    builder.setInsertionPointToStart(
        selectionGuard(builder, loc, mask, lowerer.index(0), length, slot, geometry.rowsPerPage)
            .thenBlock());
  }
  readPage(addrs, pageIdx, Value(), pageElems, dest);
  return {pageStart, length, dest, mask};
}

Value StreamLowerer::ChannelReader::allocDest(int64_t rows) {
  auto srcType = cast<MemRefType>(stream.getSource().getType());
  SmallVector<int64_t> shape{rows};
  llvm::append_range(shape, srcType.getShape().drop_front());
  auto allocType =
      memRefIn(shape, srcType.getElementType(), memSpaceOf(cast<MemRefType>(stream.getTile().getType())));
  return memref::AllocOp::create(builder, allocType);
}

void StreamLowerer::ChannelReader::readPage(Value addrs, Value pageIdx, Value inPageOffset, Value length,
                                            Value dest) {
  Value start = arith::MulIOp::create(builder, pageIdx, pageElems);
  if (inPageOffset)
    start = arith::AddIOp::create(builder, start, inPageOffset);
  auto read = PpnReadOp::create(builder, slot, addrs, start, length, dest,
                                stream.getPrefetchDepthAttr(), stream.getNumBuffersAttr());
  PpnWaitOp::create(builder, read.getToken());
}

Value StreamLowerer::ChannelReader::maskRow(Value masks, Value entry, Value length) {
  return rowView(builder, masks, entry, OpFoldResult(length), ShapedType::kDynamic);
}

void StreamLowerer::ChannelReader::fillPageMasks(Value ordinals, Value first, Value last,
                                                 Value masks, Value spanMask) {
  OpBuilder::InsertionGuard guard(builder);
  SmallVector<Value, 1> segmentInit;
  if (spanMask)
    segmentInit.push_back(lowerer.index(0));
  auto pages = scf::ForOp::create(builder, first, last, lowerer.index(1), segmentInit);
  builder.setInsertionPointToStart(pages.getBody());
  Value page = pages.getInductionVar();
  Value addrWindowIdx = arith::SubIOp::create(builder, page, first);
  Value start = arith::MulIOp::create(builder, loadIdx(builder, loc, ordinals, addrWindowIdx), rowsPerPage);
  Value length = lowerer.iterLen(start, rowsPerPage, wholeLen);
  if (!spanMask) {
    Value mask = lowerer.inlineRegion(stream.getMask(), {start, length}).front();
    memref::CopyOp::create(builder, mask, maskRow(masks, addrWindowIdx, length));
    return;
  }
  int64_t spanRows = cast<MemRefType>(spanMask.getType()).getDimSize(0);
  int64_t numEntries = cast<MemRefType>(ordinals.getType()).getDimSize(0);
  Value segmentFirst = pages.getRegionIterArg(0);
  Value outside = arith::CmpIOp::create(
      builder, arith::CmpIPredicate::uge, arith::SubIOp::create(builder, start, segmentFirst),
      lowerer.index(spanRows));
  Value opens = arith::OrIOp::create(
      builder, arith::CmpIOp::create(builder, arith::CmpIPredicate::eq, page, first), outside);
  if (numEntries > 1)
    opens = CondPeriodOp::create(builder, opens, numEntries);
  auto segment = scf::IfOp::create(builder, builder.getIndexType(), opens, true);
  {
    OpBuilder::InsertionGuard thenGuard(builder);
    builder.setInsertionPointToStart(segment.thenBlock());
    Value spanLength = lowerer.iterLen(start, lowerer.index(spanRows), wholeLen);
    Value mask = lowerer.inlineRegion(stream.getMask(), {start, spanLength}).front();
    Value dest = lowerer.subviewAlongDim(spanMask, 0, lowerer.index(0), spanLength);
    memref::CopyOp::create(builder, mask, dest);
    scf::YieldOp::create(builder, start);
    builder.setInsertionPointToStart(segment.elseBlock());
    scf::YieldOp::create(builder, segmentFirst);
  }
  Value inSpan = arith::SubIOp::create(builder, start, segment.getResult(0));
  memref::CopyOp::create(builder, lowerer.subviewAlongDim(spanMask, 0, inSpan, length),
                         maskRow(masks, addrWindowIdx, length));
  scf::YieldOp::create(builder, segment.getResult(0));
}

Value StreamLowerer::iterLen(Value start, Value maxLen, Value wholeLen) {
  return arith::MinSIOp::create(builder, arith::SubIOp::create(builder, wholeLen, start), maxLen);
}

LoopBounds StreamLowerer::workerBounds(Value worker) {
  if (!numIterations)
    return {index(0), wholeLen, chunk};
  Value numWorkersValue = index(numWorkers);
  AffineExpr dim0 = builder.getAffineDimExpr(0);
  Value perWorker =
      affine::AffineApplyOp::create(builder, AffineMap::get(1, 0, dim0.floorDiv(numWorkers)), numIterations);
  Value remainder =
      affine::AffineApplyOp::create(builder, AffineMap::get(1, 0, dim0 % numWorkers), numIterations);
  Value firstChunk = arith::AddIOp::create(builder, arith::MulIOp::create(builder, worker, perWorker),
                                           arith::MinSIOp::create(builder, worker, remainder));
  Value lower = arith::MinSIOp::create(builder, arith::MulIOp::create(builder, firstChunk, chunk), wholeLen);
  Value workerChunks = arith::CeilDivSIOp::create(
      builder, arith::SubIOp::create(builder, numIterations, worker), numWorkersValue);
  Value chunkEnd = arith::AddIOp::create(builder, lower, arith::MulIOp::create(builder, workerChunks, chunk));
  Value upper = arith::MinSIOp::create(builder, chunkEnd, wholeLen);
  return {lower, upper, chunk};
}

StreamLowerer::TileSource StreamLowerer::viewTile(scf::ForOp iterLoop) {
  Value start = iterLoop.getInductionVar();
  Value length = iterLen(start, chunk, wholeLen);
  return {start, length, subviewAlongDim(stream.getSource(), stream.getDim(), start, length), Value()};
}

void StreamLowerer::storeResults(Value worker, Value packStart, ResultRange results) {
  for (auto [result, value] : llvm::zip(stream.getResults(), results)) {
    if (!workerLoop) {
      result.replaceAllUsesWith(value);
      continue;
    }
    StreamTie tie = stream.tieOf(result);
    if (tie.kind == StreamOperandKind::reduction) {
      storeWorkerValue(value, workerPartials[tie.pos], worker);
      continue;
    }
    OpBuilder before(workerLoop);
    Value cell = memref::AllocOp::create(before, loc, memRefIn({1}, value.getType(), kTaskSpace));
    storeWorkerValue(value, cell, worker);
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointAfter(workerLoop);
    result.replaceAllUsesWith(memref::LoadOp::create(builder, cell, index(0)));
  }
  if (packStart) {
    Value numPacked = arith::SubIOp::create(builder, results.back(), packStart);
    Value count = arith::IndexCastOp::create(builder, builder.getI32Type(), numPacked);
    if (packCounts)
      storeWorkerValue(count, packCounts, worker);
    else
      storeWorkerValue(count, stream.getPackCount(), {});
  }
}

LogicalResult StreamLowerer::lower() {
  if (stream.getPackCount() && numWorkers > 1) {
    packStarts = memref::AllocOp::create(builder, memRefIn({numWorkers}, builder.getIndexType(), kTaskSpace));
    packCounts = memref::AllocOp::create(builder, memRefIn({numWorkers}, builder.getI32Type(), kTaskSpace));
    for (Value dest : stream.getPacks())
      packed.push_back(allocPromotedView(builder, loc, dest, kTaskSpace));
  } else {
    llvm::append_range(packed, stream.getPacks());
  }
  bool pagePacks = packStarts && stream.getRead() == StreamRead::page;
  std::optional<ChannelReader> channel;
  if (stream.isChannelPartitioned()) {
    auto geometry = pageGeometryOf(model, stream);
    if (failed(geometry))
      return stream.emitOpError("expected whole rows within each flash page");
    channel.emplace(*this, *geometry);
    if (pagePacks)
      channel->writePackStarts();
  } else {
    chunk = index(*stream.getChunk());
    wholeLen = dimValue(builder, loc, stream.getSource(), stream.getDim());
    if (numWorkers > 1)
      numIterations = arith::CeilDivSIOp::create(builder, wholeLen, chunk);
  }
  Value worker;
  if (isWorkerScope(stream)) {
    workerLoop = beginWorkers(numWorkers);
    worker = workerLoop.getInductionVar(0);
  }
  SmallVector<Value> seeds(stream.getIterInits());
  workerPartials.resize(stream.getCombine().size());
  for (unsigned pos = 0; pos < workerPartials.size(); ++pos)
    seeds[pos] = seedReduction(pos, worker);
  SmallVector<Value> inits = llvm::to_vector(llvm::make_filter_range(seeds, isNonBufferValue));
  auto [lower, upper, step] = channel ? channel->segmentBounds(worker) : workerBounds(worker);
  Value packStart;
  if (!packed.empty()) {
    packStart = pagePacks ? channel->packStartOf(worker) : lower;
    inits.push_back(packStart);
  }

  scf::ForOp window;
  if (channel) {
    Value entries = index(*stream.getNumEntries());
    window = scf::ForOp::create(builder, lower, upper, entries, inits);
    builder.setInsertionPointToStart(window.getBody());
    lower = window.getInductionVar();
    upper = arith::MinSIOp::create(builder, arith::AddIOp::create(builder, lower, entries), upper);
  }
  auto loop = scf::ForOp::create(builder, lower, upper, step,
                                 window ? ValueRange(window.getRegionIterArgs()) : ValueRange(inits));
  if (inits.empty())
    loop.getBody()->getTerminator()->erase();
  else if (window)
    scf::YieldOp::create(builder, loop.getResults());
  builder.setInsertionPointToStart(loop.getBody());
  TileSource tile = channel ? channel->readTile(loop, window) : viewTile(loop);
  if (failed(buildIterBody(loop, tile, seeds)))
    return failure();

  scf::ForOp outer = window ? window : loop;
  builder.setInsertionPointAfter(outer);
  if (packStarts && !pagePacks)
    storeWorkerValue(packStart, packStarts, worker);
  storeResults(worker, packStart, outer.getResults());
  if (workerLoop) {
    builder.setInsertionPointAfter(workerLoop);
    if (!workerPartials.empty())
      mergePartials();
    if (packCounts) {
      auto merge = MergeSparseOp::create(builder, builder.getIndexType(), packed, packStarts,
                                         packCounts, stream.getPacks(), !stream.isChannelPartitioned());
      Value total = arith::IndexCastOp::create(builder, builder.getI32Type(), merge.getCount());
      memref::StoreOp::create(builder, total, stream.getPackCount());
    }
  }
  stream.erase();
  return success();
}

struct LowerStreamsPass : public epic::impl::LowerStreamsBase<LowerStreamsPass> {
  void runOnOperation() override {
    for (TaskOp task : collectOps<TaskOp>(getOperation())) {
      for (StreamOp stream : collectOps<StreamOp>(task))
        if (failed(StreamLowerer(stream).lower()))
          return signalPassFailure();
      promoteKernelBuffers(task);
    }
  }
};

}
