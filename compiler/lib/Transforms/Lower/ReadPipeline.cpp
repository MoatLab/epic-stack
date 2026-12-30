// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "FlashLowering.h"
#include "TaskBuffers.h"

#include "Analysis/BufferAccess.h"
#include "Analysis/CandidateDiagnostics.h"
#include "Analysis/DefUse.h"
#include "Analysis/FlashAccess.h"
#include "Analysis/LoopDependence.h"
#include "Analysis/SizeAnalysis.h"
#include "Epic/EpicDialect.h"
#include "Epic/CsdModel.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/MapVector.h"

#include <map>

using namespace mlir;
using namespace mlir::epic;

namespace {

std::optional<HyperrectangularSlice> touchedSlice(Value base, Value buffer, Operation *user) {
  Operation *accessor = user;
  while (buffer != base) {
    accessor = buffer.getDefiningOp();
    buffer = accessor ? viewSrc(accessor) : Value();
    if (!buffer)
      return std::nullopt;
  }
  return accessedSlice(accessor);
}

struct PrefetchedRead {
  AsyncTransferOpInterface issue;
  int64_t depth;
  int64_t numBuffers;
  scf::IfOp guard;
  AsyncWaitOpInterface wait;
  memref::AllocOp destAlloc;
  SmallVector<ReifiedDimSize, 0> bounds;
  memref::AllocOp storage;
  Value stride;
  PpnReadOp pageRead;
  int64_t pageElems = 0;

  void allocateRing(OpBuilder &builder, scf::ForOp loop);
  Value ringView(OpBuilder &builder, Value index, const IRMapping &atIter);

  Operation *launch() { return guard ? guard.getOperation() : issue.getOperation(); }
  int64_t readLead() const { return pageRead ? 1 : depth; }
  int64_t senseLead() const { return depth + 1; }
};

class ReadPipeline {
public:
  ReadPipeline(scf::ForOp loop, MutableArrayRef<PrefetchedRead> reads)
      : loop(loop), body(loop.getBody()), reads(reads) {}

  LogicalResult run(RewriterBase &rewriter);

private:
  InFlightDiagnostic reject(PrefetchedRead &read) {
    InFlightDiagnostic diag = emitOutcome(read.issue, Outcome::infeasible);
    StringRef plural = read.depth == 1 ? "" : "s";
    diag << "states " << read.depth << " read" << plural
         << " in flight, and its loop cannot be pipelined to that "
            "depth: ";
    return diag;
  }
  LogicalResult prepareGuard(PrefetchedRead &read);
  bool isAfterWait(PrefetchedRead &read, Operation *user, Operation *waitTop);
  LogicalResult checkRead(PrefetchedRead &read);
  bool stableInput(OpOperand &use);
  LogicalResult checkInputs(Operation &op, PrefetchedRead &read);

  struct Stage {
    SmallVector<Operation *> ops;
    SmallVector<PrefetchedRead *> sensed;
  };
  LogicalResult planStages();

  Value phase(Value iv, int64_t period);
  void finishThisStage(RewriterBase &rewriter);
  void buildPipelinedFor(RewriterBase &rewriter);

  void emitStage(OpBuilder &builder, Value iv, int64_t lead, const Stage &stage);

  scf::ForOp loop;
  Block *body;
  MutableArrayRef<PrefetchedRead> reads;
  llvm::SmallMapVector<Operation *, int64_t, 2> savedOps;
  std::map<int64_t, Stage, std::greater<>> stages;
  DenseMap<Value, Value> cells;
  DenseMap<std::pair<Value, int64_t>, Value> phases;
  int64_t numCells;
  DenseMap<Operation *, PrefetchedRead *> readOps;
  DenseMap<Operation *, llvm::SmallSetVector<int64_t, 3>> leads;
  llvm::SmallDenseSet<Attribute, 4> lockedSlots;
};

bool ReadPipeline::isAfterWait(PrefetchedRead &read, Operation *user, Operation *waitTop) {
  Operation *bodyOp = body->findAncestorOpInBlock(*user);
  if (bodyOp != waitTop)
    return waitTop->isBeforeInBlock(bodyOp);
  return user->getBlock() == read.wait->getBlock() && read.wait->isBeforeInBlock(user);
}

LogicalResult ReadPipeline::checkRead(PrefetchedRead &read) {
  Value dest = read.issue.getDest();
  Value root = viewRoot(dest);
  Value destRoot;
  std::optional<HyperrectangularSlice> destSlice;
  if (auto alloc = root.getDefiningOp<memref::AllocOp>(); alloc && alloc->getBlock() == body) {
    if (read.numBuffers <= read.readLead())
      return reject(read) << read.numBuffers << " buffers cannot hold the current read and "
                          << read.readLead() << " prefetched reads";
    read.destAlloc = alloc;
    MemRefType type = alloc.getType();
    if (read.pageRead && (!type.hasStaticShape() || type.getNumElements() > read.pageElems))
      return reject(read) << "the destination buffer " << type
                          << " may hold more than one flash page an iteration, and the "
                             "sense ahead of a direct-path read names one page";
    for (Value size : alloc.getDynamicSizes()) {
      auto bound = boundOutside(size, loop);
      if (failed(bound))
        return reject(read) << "the destination buffer " << type
                            << " has a dimension size an iteration computes, "
                               "and no value before the loop bounds it";
      read.bounds.push_back(std::move(*bound));
    }
  } else {
    destRoot = viewRoot(dest, [&](Operation *view) { return loop->isProperAncestor(view); });
    destSlice = touchedSlice(destRoot, dest, read.issue);
    if (definedWithin(destRoot, loop) || !destSlice || mayOverlapLaterIter(*destSlice, *destSlice, loop))
      return reject(read) << "the read's destination is a buffer that is not allocated per "
                             "iteration, and two iterations' destinations may overlap";
  }

  AsyncTransferOpInterface issue = read.issue;
  Value token = issue.getToken();
  if (!token.hasOneUse())
    return reject(read) << std::distance(token.use_begin(), token.use_end())
                        << " waits complete the read, where one must";
  read.wait = dyn_cast<AsyncWaitOpInterface>(*token.user_begin());
  if (!read.wait)
    return reject(read) << "the read token must be consumed by a wait";

  Operation *waitTop = body->findAncestorOpInBlock(*read.wait);
  for (OpOperand *use : aliasUses(root)) {
    Value buffer = use->get();
    Operation *user = use->getOwner();
    bool isOutsideAccess = viewResultOf(user, buffer) || !loop->isAncestor(user);
    if (user == issue.getOperation() || isa<memref::DimOp>(user) || isOutsideAccess)
      continue;
    std::optional<HyperrectangularSlice> touched;
    if (destSlice) {
      touched = touchedSlice(destRoot, buffer, user);
      if (!touched || mayOverlapLaterIter(*touched, *destSlice, loop))
        return reject(read) << "'" << user->getName()
                            << "' may access elements in the destination of a later "
                               "iteration's read";
    }
    if (!readOps.contains(user) && isAfterWait(read, user, waitTop))
      continue;
    if (touched) {
      FailureOr<bool> overlaps =
          ValueBoundsConstraintSet::areOverlappingSlices(loop.getContext(), *touched, *destSlice);
      if (succeeded(overlaps) && !*overlaps)
        continue;
    }
    return reject(read) << "'" << user->getName()
                        << "' accesses the destination buffer before the wait "
                           "that completes it";
  }
  return success();
}

// Advancing a load is safe when the only stores to its buffer are
// later in the iteration and cannot reach any future load.
bool ReadPipeline::stableInput(OpOperand &use) {
  for (OpOperand *writer : aliasUses(viewRoot(use.get()))) {
    Operation *op = writer->getOwner();
    if (!loop->isProperAncestor(op) || !accessOf(*writer).writes)
      continue;
    auto load = dyn_cast<memref::LoadOp>(use.getOwner());
    auto store = dyn_cast<memref::StoreOp>(op);
    if (!load || !store || writer->get() != use.get() || !loop.isDefinedOutsideOfLoop(use.get()) ||
        !body->findAncestorOpInBlock(*load)->isBeforeInBlock(body->findAncestorOpInBlock(*store)) ||
        mayOverlapLaterIter(*accessedSlice(store), *accessedSlice(load), loop))
      return false;
  }
  return true;
}

// A guarded transfer is a single launch. Expose its address calculations
// to earlier stages only when they can safely execute on skipped iterations.
LogicalResult ReadPipeline::prepareGuard(PrefetchedRead &read) {
  scf::IfOp guard = read.guard;
  if (guard.getNumResults() || !guard.getElseRegion().empty() ||
      read.issue->getBlock() != guard.thenBlock() || read.wait->getBlock() != guard.thenBlock())
    return reject(read) << "a guarded read and wait must share a single then block";
  eraseDeadOps(guard);
  for (Operation &op : llvm::make_early_inc_range(guard.thenBlock()->without_terminator())) {
    if (&op == read.issue.getOperation() || &op == read.wait.getOperation())
      continue;
    if (!isPure(&op))
      return reject(read) << "'" << op.getName() << "' cannot be moved outside the read's 'scf.if'";
    op.moveBefore(guard);
  }
  readOps[guard] = &read;
  return success();
}

LogicalResult ReadPipeline::checkInputs(Operation &op, PrefetchedRead &read) {
  if (!readOps.contains(&op)) {
    auto effects = getEffectsRecursively(&op);
    if (!effects || !llvm::all_of(*effects, [](const auto &effect) {
          return isa<MemoryEffects::Read>(effect.getEffect());
        }))
      return reject(read) << "'" << op.getName() << "' has effects that cannot execute ahead";
  }
  WalkResult walked = op.walk([&](Operation *nested) {
    for (OpOperand &use : nested->getOpOperands()) {
      if (!isa<BaseMemRefType>(use.get().getType()))
        continue;
      Access access = accessOf(use);
      if (!access.reads && !access.writes)
        continue;
      Value root = viewRoot(use.get());
      if (auto ref = root.getDefiningOp<SlotRefOp>(); ref && lockedSlots.contains(ref.getSlotAttr())) {
        reject(read) << "'" << nested->getName() << "' accesses an object an iteration locks";
        return WalkResult::interrupt();
      }
      if (access.reads && !stableInput(use)) {
        reject(read) << "'" << nested->getName() << "' depends on a buffer written in the loop";
        return WalkResult::interrupt();
      }
    }
    return WalkResult::advance();
  });
  return failure(walked.wasInterrupted());
}

LogicalResult ReadPipeline::planStages() {
  loop.walk([&](LockOp lock) { lockedSlots.insert_range(lock.getSlots()); });
  auto require = [&](Value value, int64_t lead) {
    if (Operation *def = definingOpInBlock(value, body))
      leads[def].insert(lead);
  };
  leads[body->getTerminator()].insert(0);
  for (PrefetchedRead &read : reads) {
    leads[read.launch()].insert(read.readLead());
    if (read.guard)
      require(read.guard.getCondition(), 0);
    if (!read.pageRead)
      continue;
    int64_t sense = read.senseLead();
    stages[sense].sensed.push_back(&read);
    require(read.pageRead.getStart(), sense);
    require(read.pageRead.getLen(), sense);
    if (read.guard)
      require(read.guard.getCondition(), sense);
  }

  // A lead of zero keeps the operation in the original iteration. Propagate
  // other leads backwards from the reads and their page senses.
  for (Operation &op : llvm::reverse(*body)) {
    auto *read = readOps.lookup(&op);
    auto &required = leads[&op];
    bool pure = isPure(&op);
    if (read && &op == read->launch())
      required.remove(0);
    else if (required.empty() && !pure)
      required.insert(0);
    if (required.empty())
      continue;

    int64_t first = *llvm::max_element(required);
    if (first && !pure && failed(checkInputs(op, read ? *read : reads.front())))
      return failure();
    for (int64_t lead : required)
      if (lead)
        stages[lead].ops.push_back(&op);

    // Clone pure arithmetic. Read shared scalars once and keep them in a ring.
    if (!read && !pure && required.size() > 1) {
      if (!llvm::all_of(op.getResultTypes(), [](Type type) { return type.isIntOrIndexOrFloat(); }))
        return reject(reads.front()) << "'" << op.getName() << "' shares a non-scalar value across stages";
      savedOps[&op] = first;
      required.clear();
      required.insert(first);
    }
    bool carried = false;
    SmallVector<int64_t, 3> inputs(required.begin(), required.end());
    visitOperandsDefinedAbove(&op, [&](OpOperand *use) {
      Value value = use->get();
      if (Operation *def = definingOpInBlock(value, body))
        leads[def].insert_range(inputs);
      else if (value.getParentBlock() == body && value != loop.getInductionVar())
        carried = true;
    });
    if (first && carried)
      return reject(reads.front()) << "'" << op.getName() << "' depends on a loop-carried value";
  }
  return success();
}

LogicalResult ReadPipeline::run(RewriterBase &rewriter) {
  // Only issues are registered while checking for competing reads.
  for (PrefetchedRead &read : reads)
    readOps[read.issue] = &read;
  for (PrefetchedRead &read : reads)
    if (failed(checkRead(read)))
      return failure();
  for (PrefetchedRead &read : reads) {
    if (read.launch()->getBlock() != body)
      return reject(read) << "the launch is nested inside another region";
    if (read.guard && failed(prepareGuard(read)))
      return failure();
    readOps[read.wait] = &read;
    if (read.destAlloc)
      readOps[read.destAlloc] = &read;
  }
  if (failed(planStages()))
    return failure();
  numCells = stages.begin()->first + 1;
  if (auto iters = loop.getStaticTripCount()) {
    if (iters->isZero())
      return success();
    numCells = iters->getLimitedValue(numCells);
    for (PrefetchedRead &read : reads)
      read.numBuffers = iters->getLimitedValue(read.numBuffers);
  }
  for (PrefetchedRead &read : reads) {
    if (read.guard) {
      rewriter.setInsertionPointAfter(read.guard);
      auto wait = scf::IfOp::create(rewriter, read.guard.getLoc(), read.guard.getCondition(), false);
      read.wait->moveBefore(wait.thenBlock()->getTerminator());
      leads[wait].insert(0);
    }
    if (read.destAlloc)
      read.allocateRing(rewriter, loop);
  }
  buildPipelinedFor(rewriter);
  return success();
}

void PrefetchedRead::allocateRing(OpBuilder &builder, scf::ForOp loop) {
  Location loc = destAlloc.getLoc();
  MemRefType type = destAlloc.getType();
  SmallVector<Value> largestSizes;
  builder.setInsertionPoint(loop);
  for (const ReifiedDimSize &bound : bounds)
    largestSizes.push_back(getValueOrCreateConstantIndexOp(builder, loc, bound.materialize(builder, loc)));
  stride = allocationBoundBytes(builder, loc, destAlloc.getResult(), largestSizes);
  if (auto alignment = destAlloc.getAlignment(); alignment && unitBytes(type) % *alignment) {
    Value unit = arith::ConstantIndexOp::create(builder, loc, *alignment);
    Value units = builder.createOrFold<arith::CeilDivSIOp>(loc, stride, unit);
    stride = builder.createOrFold<arith::MulIOp>(loc, units, unit);
  }
  Value ringBytes = builder.createOrFold<arith::MulIOp>(
      loc, stride, arith::ConstantIndexOp::create(builder, loc, numBuffers));
  storage = allocByteStorage(builder, destAlloc, getAsOpFoldResult(ringBytes), destAlloc.getAlignmentAttr());
}

Value PrefetchedRead::ringView(OpBuilder &builder, Value index, const IRMapping &atIter) {
  Location loc = destAlloc.getLoc();
  Value shift = arith::MulIOp::create(builder, loc, index, stride);
  SmallVector<Value> sizes;
  for (Value size : destAlloc.getDynamicSizes())
    sizes.push_back(atIter.lookupOrDefault(size));
  return memref::ViewOp::create(builder, loc, destAlloc.getType(), storage, shift, sizes);
}

Value ReadPipeline::phase(Value iv, int64_t period) {
  Value &index = phases[{iv, period}];
  if (!index) {
    OpBuilder builder = OpBuilder::atBlockBegin(iv.getParentBlock());
    Value iteration = arith::FloorDivSIOp::create(
        builder, loop.getLoc(), arith::SubIOp::create(builder, loop.getLoc(), iv, loop.getLowerBound()), loop.getStep());
    auto phase = AffineMap::get(1, 0, builder.getAffineDimExpr(0) % period);
    index = affine::AffineApplyOp::create(builder, loop.getLoc(), phase, iteration);
  }
  return index;
}

void ReadPipeline::finishThisStage(RewriterBase &rewriter) {
  SmallVector<Operation *> deadOps;
  for (Operation &op : loop.getBody()->without_terminator())
    if (!leads.at(&op).contains(0))
      deadOps.push_back(&op);
  Value iv = loop.getInductionVar();
  Value index = phase(iv, numCells);
  auto restore = [&](Value value, Operation *at) {
    rewriter.setInsertionPoint(at);
    Value loaded = memref::LoadOp::create(rewriter, loop.getLoc(), cells.at(value), index);
    rewriter.replaceAllUsesWith(value, loaded);
  };
  for (Operation *op : savedOps.keys())
    for (Value value : op->getResults())
      restore(value, op);
  for (PrefetchedRead &read : reads) {
    if (read.destAlloc && leads.at(read.destAlloc).contains(0)) {
      rewriter.setInsertionPoint(read.destAlloc);
      rewriter.replaceOp(read.destAlloc, read.ringView(rewriter, phase(iv, read.numBuffers), {}));
    }
    restore(read.issue.getToken(), read.wait);
  }
  for (Operation *op : llvm::reverse(deadOps))
    rewriter.eraseOp(op);
}

void ReadPipeline::emitStage(OpBuilder &builder, Value iv, int64_t lead, const Stage &stage) {
  Location loc = loop.getLoc();
  IRMapping atIter;
  atIter.map(loop.getInductionVar(), iv);
  auto save = [&](Value value) {
    memref::StoreOp::create(builder, loc, atIter.lookup(value), cells.at(value), phase(iv, numCells));
  };
  for (Operation *op : llvm::reverse(stage.ops)) {
    PrefetchedRead *read = readOps.lookup(op);
    if (read && op == read->destAlloc) {
      atIter.map(read->destAlloc.getResult(), read->ringView(builder, phase(iv, read->numBuffers), atIter));
      continue;
    }
    int64_t owner = savedOps.lookup(op);
    if (owner && owner != lead) {
      for (Value value : op->getResults())
        atIter.map(value, memref::LoadOp::create(builder, loc, cells.at(value), phase(iv, numCells)));
      continue;
    }
    builder.clone(*op, atIter);
    if (owner)
      llvm::for_each(op->getResults(), save);
    if (read && op == read->launch()) {
      OpBuilder::InsertionGuard guard(builder);
      builder.setInsertionPointAfterValue(atIter.lookup(read->issue.getToken()));
      save(read->issue.getToken());
    }
  }
  for (PrefetchedRead *read : stage.sensed) {
    PpnReadOp pageRead = read->pageRead;
    auto createSense = [&](OpBuilder &at, Value start, Value elems) {
      PpnSenseOp::create(at, loc, pageRead.getSource(), start, elems,
                         pageRead.getDest().getType().getElementType());
    };
    Value start = atIter.lookupOrDefault(pageRead.getStart());
    Value length = atIter.lookupOrDefault(pageRead.getLen());
    Value elems = arith::MinSIOp::create(
        builder, loc, length, arith::ConstantIndexOp::create(builder, loc, read->pageElems));
    if (!read->guard) {
      createSense(builder, start, elems);
      continue;
    }
    auto iterGuard =
        scf::IfOp::create(builder, loc, atIter.lookupOrDefault(read->guard.getCondition()), false);
    OpBuilder thenBuilder(iterGuard.thenBlock()->getTerminator());
    createSense(thenBuilder, start, elems);
  }
}

void ReadPipeline::buildPipelinedFor(RewriterBase &rewriter) {
  SmallVector<int64_t> stageLeads(llvm::make_first_range(stages));
  stageLeads.push_back(0);
  Location loc = loop.getLoc();
  rewriter.setInsertionPoint(loop);
  MemorySpace space = unitSpace(csdModel(loop.getContext()), loop.getContext(), workerPlacement(loop));
  auto allocate = [&](Value value) {
    cells[value] = memref::AllocOp::create(rewriter, loc, memRefIn({numCells}, value.getType(), space));
  };
  for (Operation *op : savedOps.keys())
    llvm::for_each(op->getResults(), allocate);
  for (PrefetchedRead &read : reads)
    allocate(read.issue.getToken());

  auto pipelined = PipelinedForOp::create(
      rewriter, loc, loop.getResultTypes(), loop.getLowerBound(), loop.getUpperBound(), loop.getStep(),
      loop.getInitArgs(), stageLeads, stageLeads.size());
  for (auto [idx, group] : llvm::enumerate(stages)) {
    Block *block = rewriter.createBlock(&pipelined.getStages()[idx], {}, {rewriter.getIndexType()}, {loc});
    OpBuilder builder = OpBuilder::atBlockEnd(block);
    emitStage(builder, block->getArgument(0), group.first, group.second);
    YieldOp::create(builder, loc);
  }

  finishThisStage(rewriter);
  Region &thisStage = pipelined.getStages().back();
  thisStage.takeBody(loop.getRegion());
  auto yield = cast<scf::YieldOp>(thisStage.front().getTerminator());
  rewriter.setInsertionPoint(yield);
  rewriter.replaceOpWithNewOp<YieldOp>(yield, yield.getOperands());
  rewriter.replaceOp(loop, pipelined.getResults());
}
}

LogicalResult epic::pipelineReads(ProgramOp program) {
  const CsdModel &model = csdModel(program.getContext());
  IRRewriter rewriter(program.getContext());
  SmallVector<PrefetchedRead, 2> pending;
  WalkResult walked = program.walk([&](Operation *op) {
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      size_t begin = pending.size();
      while (begin && loop->isAncestor(pending[begin - 1].issue))
        --begin;
      if (begin != pending.size()) {
        ReadPipeline pipeline(loop, MutableArrayRef(pending).drop_front(begin));
        if (failed(pipeline.run(rewriter)))
          return WalkResult::interrupt();
        pending.truncate(begin);
      }
      return WalkResult::advance();
    }
    auto issue = dyn_cast<AsyncTransferOpInterface>(op);
    if (!issue)
      return WalkResult::advance();
    int64_t depth = issue.getPrefetchDepth().value_or(0);
    auto buffers = issue.getNumBuffers();
    issue.dropPipelineAttrs();
    if (!depth)
      return WalkResult::advance();
    PrefetchedRead &read = pending.emplace_back();
    read.issue = issue;
    read.depth = depth;
    read.guard = dyn_cast<scf::IfOp>(op->getParentOp());
    read.pageRead = dyn_cast<PpnReadOp>(op);
    if (read.pageRead)
      read.pageElems = pageElemsOf(model, read.pageRead.getDest().getType().getElementType());
    read.numBuffers = buffers.value_or(read.readLead() + 1);
    return WalkResult::advance();
  });
  if (walked.wasInterrupted())
    return failure();
  if (!pending.empty())
    return emitOutcome(pending.front().issue, Outcome::infeasible)
           << "states " << pending.front().depth << " reads in flight, and no 'scf.for' encloses it";
  return success();
}
