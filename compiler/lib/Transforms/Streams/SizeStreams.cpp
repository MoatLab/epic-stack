// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "StreamScheduler.h"
#include "StreamBuilder.h"

#include "llvm/ADT/MapVector.h"
#include "llvm/Support/MathExtras.h"

#include "Analysis/CandidateDiagnostics.h"
#include "Analysis/DefUse.h"
#include "Analysis/LoopDependence.h"
#include "Analysis/SizeAnalysis.h"
#include "Analysis/StreamMemory.h"
#include "Analysis/TilingAnalysis.h"

#include <algorithm>

using namespace mlir;
using namespace mlir::epic;

namespace {

struct WorkerPlan {
  StreamPlan::Parameter count{1};
  bool needsTask = false;
  bool launchBelow = false;
};

StreamPlan::Parameter rangeWorkers(StreamOp stream, SizeResolver &whole, const StreamScheduler &scheduler) {
  auto placement = placementOf(stream);
  if (!placement || !isSplittableStream(stream))
    return {1};
  bool transfer = stream.getRead() == StreamRead::transfer;
  if (transfer && stream.getPackCount())
    return {1};
  auto size = whole.of(stream.getSource(), stream.getDim());
  if (!size || size->value <= 1)
    return {1};
  int64_t rowsPerTrip = stream.getLogicalLen().value_or(1);
  if (!transfer)
    rowsPerTrip = scheduler.overrides.get({StreamField::chunk, stream}).value_or(rowsPerTrip);
  int64_t trips = llvm::divideCeil(size->value, rowsPerTrip);
  int64_t limit = std::min(scheduler.model.numCores(*placement), trips);
  int64_t requested = scheduler.overrides.get({StreamField::numWorkers, stream}).value_or(limit);
  return {std::min(requested, limit), limit};
}

int64_t rowsPerPart(int64_t rows, int64_t unit, int64_t parts) {
  return llvm::alignTo(llvm::divideCeil(rows, parts), unit);
}

bool needsTileDma(StreamOp stream, StreamOp outer, ComputeUnit unit, bool kernel, const CsdModel &model) {
  if (!hasDataUsers(stream.getTile()) || unitHolding(getValueLocation(stream.getSource()), model))
    return false;
  if (kernel || (model.hasLocalMem(unit) && !model.kernelCopiesBuffers(unit)))
    return true;
  if (!outer || !model.kernelComputesInLocalMem(unit))
    return false;
  Operation *owner = viewRoot(stream.getSource()).getParentBlock()->getParentOp();
  return !outer->isAncestor(owner);
}

LogicalResult sizeStream(StreamOp stream, SizeResolver &sizes, const WorkerPlan &plan,
                         StreamScheduler &scheduler) {
  const auto &model = scheduler.model;
  auto placement = placementOf(stream);
  if (!placement)
    return stream.emitOpError("expected placement before sizing");
  auto extent = sizes.of(stream.getSource(), stream.getDim());
  auto bytes = sizes.bytes(stream.getSource());
  if (!extent || extent->value <= 0 || !bytes || bytes->value <= 0)
    return stream.emitOpError("expected a bounded source shape with positive extents");
  StreamOp outer = stream.enclosingWorkerStream();
  bool transfer = stream.getRead() == StreamRead::transfer;
  if (outer && transfer)
    return emitOutcome(stream, Outcome::infeasible)
           << "reads its flash source by a transfer inside the workers or kernel of the stream at " << outer.getLoc();
  auto workers = outer ? StreamPlan::Parameter{1} : plan.count;
  bool kernel = !outer && (workers.value > 1 || !plan.launchBelow) && model.kernelComputesInLocalMem(placement);
  if (stream.isChannelPartitioned()) {
    if (workers.value != model.flash().channels)
      return emitOutcome(stream, Outcome::infeasible) << "channel partitioning requires one worker per channel";
    stream.setKernel(kernel);
    return success();
  }

  bool dma = needsTileDma(stream, outer, *placement, kernel, model);
  int64_t rows = extent->value;
  int64_t logicalLen = stream.getLogicalLen().value_or(1);

  // Keep adjacent FTL chunks from transferring a shared boundary page twice.
  Bytes rowBytes = bytes->value / rows;
  int64_t unit = logicalLen;
  bool unmaskedTransfer = transfer && !stream.isMasked();
  if (unmaskedTransfer && model.flash().pageBytes % rowBytes == 0) {
    int64_t perPage = model.flash().pageBytes / rowBytes;
    if (perPage % unit == 0)
      unit = perPage;
  }

  bool tuneBatch = workers.limit == 1 || transfer || dma || kernel || stream.getPackCount();
  ParameterKey batch{StreamField::chunk, stream};
  int64_t chunk;
  if (auto requested = tuneBatch ? scheduler.overrides.get(batch) : std::nullopt)
    chunk = llvm::alignTo(std::min(*requested, rows), unit);
  else {
    // Workers share a single FTL batch. Spread full reads across the available dies.
    const Flash &flash = model.flash();
    int64_t batches = unmaskedTransfer ? bytes->value / flash.pageBytes / flash.numDies() : 1;
    int64_t sharing = outer ? *outer.getNumWorkers() : workers.value;
    Bytes share = workerBudget(stream, *placement, transfer ? 1 : sharing, model, sizes);
    bool localDma = dma && !transfer;
    Bytes perRow = unmaskedTransfer || localDma ? 2 * rowBytes : rowBytes;
    if (localDma)
      for (Value dest : stream.getPacks())
        perRow += elemByteWidth(getElementTypeOrSelf(dest));
    int64_t capacity = llvm::alignDown(share / perRow, unit);
    chunk = std::min(rowsPerPart(rows, unit, std::max(workers.value, batches)), std::max(unit, capacity));
  }
  if (tuneBatch)
    scheduler.plan.parameters[batch] = {chunk, int64_t(llvm::alignTo(rows, unit)), unit};
  scheduler.plan.parameters[{StreamField::numWorkers, stream}] = workers;
  if (transfer) {
    bool separate = workers.value > 1 || kernel || !stream.isWholeLogicalTile(chunk);
    if (separate && stream.getPackCount())
      return emitOutcome(stream, Outcome::infeasible) << "cannot pack results across worker loops";
    insertTileRead(stream, chunk, separate);
    if (!separate)
      return success();
    chunk = rowsPerPart(chunk, logicalLen, workers.value);
  }
  stream.setChunk(chunk);
  stream.setNumWorkers(workers.value);
  stream.setKernel(kernel);
  stream.setRead(dma ? StreamRead::dma : StreamRead::in_place);
  return success();
}

}

void StreamPlan::forEachAdjustment(const StreamOverrides &base, const StreamPlan *before,
                                   function_ref<void(StreamField, StreamOverrides)> visit) const {
  for (const auto &[key, setting] : parameters) {
    if (before && before->parameters.contains(key))
      continue;
    auto [current, limit, step] = setting;
    SmallVector<int64_t, 3> choices;
    if (key.field == StreamField::numCoveredLoops) {
      for (int64_t depth = 0; depth <= limit; ++depth)
        choices.push_back(depth);
    } else {
      int64_t half = std::max<int64_t>(step, llvm::alignDown(current / 2, step));
      choices = {half, current + std::min(current, limit - current)};
      if (key.field == StreamField::numWorkers && half > 1)
        choices.push_back(1);
    }
    for (int64_t choice : choices) {
      if (choice == current)
        continue;
      StreamOverrides next = base;
      next.values[key] = choice;
      if (key.field == StreamField::numWorkers) {
        ParameterKey batch = key;
        batch.field = StreamField::chunk;
        if (auto chunk = value(batch))
          next.values[batch] = *chunk;
      }
      visit(key.field, std::move(next));
    }
  }
}

LogicalResult StreamScheduler::sizeStreams() {
  const Profile &profile = lookupProfile(func.getContext());
  SizeResolver sizes(profile), whole(profile, TileBound::whole);
  // Logical reads and channel launches must stay in the task that owns the workers.
  llvm::MapVector<StreamOp, WorkerPlan> streams;
  func.walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (auto stream = dyn_cast<StreamOp>(op))
      streams.try_emplace(stream);
    if (!isa<TransferOp>(op))
      return;
    if (auto owner = op->getParentOfType<StreamOp>())
      streams[owner].needsTask = true;
  });
  for (auto &[stream, plan] : llvm::reverse(streams)) {
    bool channel = stream.isChannelPartitioned();
    if (channel)
      plan.count = {int64_t(*stream.getNumWorkers())};
    else if (!plan.needsTask)
      plan.count = rangeWorkers(stream, whole, *this);
    if (auto parent = stream->getParentOfType<StreamOp>()) {
      auto &outer = streams[parent];
      outer.needsTask |= plan.needsTask || channel || stream.getRead() == StreamRead::transfer;
      outer.launchBelow |= plan.launchBelow || channel || plan.count.value > 1;
    }
  }
  for (auto &[stream, plan] : streams)
    if (failed(sizeStream(stream, sizes, plan, *this)))
      return failure();
  return success();
}

LogicalResult StreamScheduler::planPrefetch() {
  const Flash &flash = model.flash();
  SizeResolver sizes(lookupProfile(func.getContext()));
  DenseMap<Operation *, int64_t> queued;
  auto transfers = collectOps<TransferOp>(func);
  std::stable_partition(transfers.begin(), transfers.end(),
                        [](TransferOp op) { return op.getPrefetchDepth().has_value(); });
  for (TransferOp transfer : transfers) {
    Value source = transfer.getSource();
    if (auto unit = workerPlacement(transfer))
      return emitOutcome(transfer, Outcome::infeasible)
             << "logical flash reads require a task, but this transfer is inside a worker on '"
             << model.unitName(*unit) << "'";
    auto loop = dyn_cast<LoopLikeOpInterface>(transfer->getParentOp());
    if (!loop)
      continue;

    int64_t &pending = queued[loop];
    bool canPrefetch = !hasPrecedingAssert(transfer) && !readsCarriedRange(transfer, loop);
    int64_t available = canPrefetch ? flash.ftlQueueDepth - pending : 0;
    if (auto depth = transfer.getPrefetchDepth()) {
      if (*depth > uint64_t(available))
        return emitOutcome(transfer, Outcome::infeasible)
               << "states prefetch_depth(" << *depth << "), above the limit of " << available;
      pending += *depth;
      continue;
    }
    if (!available)
      continue;

    auto span = sizes.bytes(source);
    int64_t pages = span && span->value > 0 ? flash.pagesOf(span->value) : 1;
    // A masked transfer issues one read per page inside its own loop.
    if (transfer.getMask() && pages == 1)
      continue;
    int64_t depth = transfer.getMask() ? std::min(pages, flash.ftlPrefetchDepth())
                                       : flash.ftlPrefetchDepth(pages);
    depth = std::min(depth, available);
    transfer.setPrefetchDepth(depth);
    pending += depth;
  }
  return success();
}
