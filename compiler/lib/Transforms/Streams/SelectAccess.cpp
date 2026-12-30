// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "StreamScheduler.h"
#include "StreamBuilder.h"

#include "Analysis/BufferAccess.h"
#include "Analysis/CandidateDiagnostics.h"
#include "Analysis/DefUse.h"
#include "Analysis/FlashAccess.h"
#include "Analysis/SizeAnalysis.h"
#include "Analysis/StreamMemory.h"
#include "Analysis/TilingAnalysis.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/RegionUtils.h"

using namespace mlir;
using namespace mlir::epic;

namespace {

struct RowMask {
  Value value;
  SmallVector<Value, 1> tileLengths;
  SmallVector<OpOperand *, 2> windows;
  SmallVector<Operation *, 4> ops;
};

bool canReadPages(StreamOp stream, int64_t rowsPerPage, bool masked, const CsdModel &model) {
  if (rowsPerPage % stream.getLogicalLen().value_or(1) ||
      (masked && !stream.isWholeLogicalTile(rowsPerPage)) || hasThreadedCarry(stream))
    return false;
  if (model.flash().channels > 1 && !isSplittableStream(stream))
    return false;
  for (Value init : stream.getWindows()) {
    auto arg = dyn_cast<BlockArgument>(init);
    if (inFlash(init) || (arg && !entryFuncOf(arg)))
      return false;
  }
  return !readsFlashPerIter(stream);
}

bool maskFollowsRows(AffineMap rowsMap, AffineMap maskMap) {
  return rowsMap.getNumResults() != 0 && maskMap.getNumResults() == 1 &&
         rowsMap.getResult(0) == maskMap.getResult(0) && isa<AffineDimExpr>(maskMap.getResult(0));
}

Value maskOfRows(Value rows) {
  OpOperand *rowsUse = nullptr;
  for (OpOperand &use : rows.getUses()) {
    Operation *user = use.getOwner();
    if (isa<tensor::DimOp>(user))
      continue;
    if (rowsUse)
      return nullptr;
    rowsUse = &use;
  }
  if (!rowsUse)
    return nullptr;
  auto reader = dyn_cast<linalg::LinalgOp>(rowsUse->getOwner());
  if (!reader || !reader.isDpsInput(rowsUse))
    return nullptr;
  BlockArgument data = reader.getMatchingBlockArgument(rowsUse);
  if (!data.hasOneUse())
    return nullptr;
  auto select = dyn_cast<arith::SelectOp>(*data.user_begin());
  if (!select || select.getTrueValue() != data)
    return nullptr;
  auto condition = dyn_cast<BlockArgument>(select.getCondition());
  if (!condition || condition.getOwner() != data.getOwner())
    return nullptr;
  OpOperand *mask = reader.getMatchingOpOperand(condition);
  if (!reader.isDpsInput(mask) ||
      !maskFollowsRows(reader.getMatchingIndexingMap(rowsUse), reader.getMatchingIndexingMap(mask)))
    return nullptr;
  return mask->get();
}

RowMask selectRowMask(StreamOp stream) {
  Value mask = maskOfRows(stream.getTile());
  if (!mask)
    return {};

  RowMask result;
  SmallPtrSet<Operation *, 8> seen;
  auto collect = [&](auto &&self, Value value, OpOperand *use) -> bool {
    if (value == stream.getOffset())
      return true;
    if (auto dim = value.getDefiningOp<tensor::DimOp>(); dim && dim.getSource() == stream.getTile()) {
      result.tileLengths.push_back(value);
      return dim.getConstantIndex() == int64_t(stream.getDim());
    }
    if (stream.isBodyArg(value)) {
      auto tie = stream.getBodyArgTie(value);
      if (!tie || tie->kind != StreamOperandKind::window || !use || !overwritesInit(*use))
        return false;
      if (!llvm::is_contained(result.windows, tie->initOperand))
        result.windows.push_back(tie->initOperand);
      return true;
    }
    if (!definedWithin(value, stream))
      return true;
    Operation *op = definingOpInBlock(value, stream.getBody());
    if (!op)
      return false;
    if (!seen.insert(op).second)
      return true;
    if (!isMemoryEffectFree(op) || op->walk([](StreamOp) { return WalkResult::interrupt(); }).wasInterrupted())
      return false;
    bool valid = true;
    visitOperandsDefinedAbove(op, [&](OpOperand *operand) {
      valid = valid && self(self, operand->get(), operand->getOwner() == op ? operand : nullptr);
    });
    if (valid)
      result.ops.push_back(op);
    return valid;
  };
  if (!collect(collect, mask, nullptr))
    return {};
  result.value = mask;
  return result;
}

GatherOp indexedRead(StreamOp stream, const CsdModel &model) {
  ShapedType indices = stream.getSource().getType();
  if (stream.isMasked() || stream.getDim() != 0 || !stream.isWholeLogicalTile(1) ||
      indices.getRank() != 1 || !indices.getElementType().isSignlessIntOrIndex() ||
      !model.flashPath(placementOf(stream)).isDirect())
    return {};
  auto gathers = collectOps<GatherOp>(stream);
  if (gathers.size() != 1)
    return {};
  GatherOp gather = gathers.front();
  if (!stream.bodyContains(gather) || gather.getIndices() != stream.getTile() ||
      hasDataUsers(stream.getTile(), gather) || !isSplittableStream(stream))
    return {};
  ShapedValue table = gather.getSource();
  if (!entryArgOf(table) || !inFlash(table) || failed(pageGeometryOf(model, table.getType())) ||
      !isContiguousTensor(gather.getInit()))
    return {};
  return gather;
}

void setChannelRead(StreamOp stream, int64_t chunk, const Flash &flash, int64_t buffers) {
  stream.setChunk(chunk);
  stream.setNumWorkers(flash.channels);
  stream.setPrefetchDepth(flash.diesPerChannel);
  stream.setNumBuffers(buffers);
  stream.setNumEntries(flash.pageBytes / sizeof(epic_ppa_t));
}

LogicalResult selectFlashRead(StreamOp stream, RowMask &mask, SizeResolver &resolver, const CsdModel &model) {
  stream.setRead(StreamRead::transfer);
  auto geometry = pageGeometryOf(model, stream);
  if (failed(geometry))
    return success();
  if (!stream.isMasked() && !hasDataUsers(stream.getSource(), stream))
    mask = selectRowMask(stream);
  bool masked = stream.isMasked() || mask.value;
  auto buffers = model.flashPath(placementOf(stream)).directBuffers;
  if (!buffers || !canReadPages(stream, geometry->rowsPerPage, masked, model)) {
    if (!stream.isWholeLogicalTile())
      mask = {};
    return success();
  }
  stream.setRead(StreamRead::page);
  setChannelRead(stream, geometry->rowsPerPage, model.flash(), *buffers);
  if (!masked)
    return success();
  int64_t entries = maskedWindowLimit(stream, *geometry, model, resolver);
  if (entries)
    stream.setNumEntries(entries);
  else if (stream.isMasked())
    return emitOutcome(stream, Outcome::infeasible)
           << "not enough local memory for one masked page address after reserving "
           << *stream.getNumBuffers() << " flash page buffers";
  else
    mask = {};
  return success();
}

void buildMask(StreamOp stream, const RowMask &rowMask) {
  OpBuilder builder(stream);
  Location loc = stream.getLoc();
  builder.createBlock(&stream.getMask(), {}, {builder.getIndexType(), builder.getIndexType()}, {loc, loc});
  Value offset = stream.getMaskOffsetArg(), length = stream.getMaskLengthArg();
  IRMapping bound;
  bound.map(stream.getOffset(), offset);
  for (Value size : rowMask.tileLengths)
    bound.map(size, length);
  for (OpOperand *init : rowMask.windows) {
    StreamTie tie = stream.tieOf(*init);
    bound.map(tie.arg(), emptyWindow(builder, loc, init->get(), *tie.slicedDim(), length));
  }
  for (Operation *op : rowMask.ops)
    builder.clone(*op, bound);
  YieldOp::create(builder, loc, bound.lookupOrDefault(rowMask.value));
  Value mask = stream.getBody()->addArgument(rowMask.value.getType(), loc);
  replaceAllUsesInRegionWith(rowMask.value, mask, stream.getRegion());
  Operation *yield = stream.getBody()->getTerminator();
  builder.setInsertionPoint(yield);
  for (OpOperand &next : yield->getOpOperands()) {
    if (next.get() != mask)
      continue;
    Value tiedArg = stream.tieOf(stream->getResult(next.getOperandNumber())).arg();
    next.set(linalg::CopyOp::create(builder, stream.getLoc(), mask, tiedArg).getResult(0));
  }
}

void replaceGather(StreamOp stream, GatherOp rowsGather) {
  OpBuilder builder(rowsGather);
  Location loc = rowsGather.getLoc();
  Value rows = stream.getTile();
  Value init = rowsGather.getInit();
  if (!init.getDefiningOp<tensor::EmptyOp>())
    rows = linalg::CopyOp::create(builder, loc, rows, init).getResult(0);
  else if (rows.getType() != init.getType())
    rows = tensor::CastOp::create(builder, loc, init.getType(), rows);
  rowsGather.getResult().replaceAllUsesWith(rows);
  rowsGather.erase();
}

}

LogicalResult StreamScheduler::selectAccess() {
  retypeInSlm(func, [](Value v) { return inFlash(v) && !entryArgOf(viewRoot(v)); });
  SizeResolver resolver(lookupProfile(func.getContext()), TileBound::whole);
  for (StreamOp stream : collectOps<StreamOp>(func)) {
    RowMask mask;
    GatherOp gather;
    stream.setRead(StreamRead::in_place);
    if (stream.getRows()) {
      if (failed(pageGeometryOf(model, stream)))
        return stream.emitOpError("expected whole rows within each flash page");
    } else if (inFlash(stream.getSource()) && (stream.isMasked() || hasDataUsers(stream.getTile()))) {
      if (failed(selectFlashRead(stream, mask, resolver, model)))
        return failure();
    } else
      gather = indexedRead(stream, model);
    if (gather) {
      stream.getRowsMutable().assign(stream.getSource());
      stream.getSourceMutable().set(gather.getSource());
    }
    if (stream.getRows()) {
      auto buffers = model.flashPath(placementOf(stream)).directBuffers;
      if (!buffers)
        return emitOutcome(stream, Outcome::infeasible) << "indexed reads require direct flash access";
      setChannelRead(stream, 1, model.flash(), *buffers);
    }
    stream.getTile().setType(stream.getTileType());
    if (gather)
      replaceGather(stream, gather);
    if (mask.value)
      buildMask(stream, mask);
  }
  eraseDeadOps(func);
  return success();
}
