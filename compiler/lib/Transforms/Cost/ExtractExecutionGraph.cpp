// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "Analysis/BufferAccess.h"
#include "Analysis/ComputeOps.h"
#include "Analysis/DefUse.h"
#include "Analysis/FlashAccess.h"
#include "Analysis/SizeAnalysis.h"
#include "Analysis/TaskGraph.h"
#include "Epic/EpicKernelAbi.h"
#include "Epic/EpicOps.h"
#include "ExecutionGraph.h"
#include "Epic/CsdModel.h"

#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/Support/SaveAndRestore.h"

using namespace mlir;
using namespace mlir::epic;
using cost::Event;
using cost::EventIdx;
using cost::GuardSide;
using cost::Multiplicity;
using cost::RegionIdx;

namespace {

double anySelectedProbability(double rate, int64_t rows) {
  return 1.0 - std::pow(1.0 - rate, double(rows));
}

Multiplicity::Exactness exactnessOf(const SizeValue &size) {
  if (!size.exact)
    return Multiplicity::bounded;
  return size.profiled ? Multiplicity::profiled : Multiplicity::exact;
}

std::optional<MatrixShape> matrixShapeOf(linalg::LinalgOp linalgOp, ArrayRef<int64_t> extents) {
  if (linalgOp.getNumDpsInputs() != 2 || linalgOp.getNumDpsInits() != 1)
    return std::nullopt;
  auto dimSize = [&](ArrayRef<unsigned> loops) {
    int64_t size = 1;
    for (unsigned loop : loops)
      size *= extents[loop];
    return size;
  };
  MatrixShape shape;
  if (auto dims = linalg::inferConvolutionDims(linalgOp); succeeded(dims)) {
    if (dims->outputChannel.empty())
      return std::nullopt;
    shape.batch = dimSize(dims->depth);
    shape.rows = dimSize(dims->batch) * dimSize(dims->outputImage);
    shape.inner = dimSize(dims->filterLoop) * dimSize(dims->inputChannel);
    shape.cols = dimSize(dims->outputChannel);
  } else if (auto dims = linalg::inferContractionDims(linalgOp); succeeded(dims)) {
    shape.batch = dimSize(dims->batch);
    shape.rows = dimSize(dims->m);
    shape.inner = dimSize(dims->k);
    shape.cols = dimSize(dims->n);
  } else {
    return std::nullopt;
  }
  return shape;
}

std::optional<SizeValue> externFlops(CallExternalOp call, SizeResolver &sizes) {
  ExternOp decl = call.getExternOp();
  if (std::optional<uint64_t> opCount = decl.getOpsPerCall()) {
    SmallVector<std::optional<SizeValue>> factors{
        SizeValue{int64_t(*opCount * call.getOpsPerCallFactor().value_or(1))}};
    ArrayRef<int64_t> dims = decl.getOpsPerCallDims();
    for (size_t entry = 0; entry < dims.size(); entry += 2)
      factors.push_back(sizes.of(call->getOperand(dims[entry]), dims[entry + 1]));
    return productOfSizes(factors);
  }
  SizeValue sum{0};
  for (OpOperand &operand : call->getOpOperands()) {
    if (decl.isWriteOnly(operand.getOperandNumber()))
      continue;
    std::optional<SizeValue> count = sizes.elements(operand.get());
    if (!count)
      return std::nullopt;
    sum = sum + *count;
  }
  return sum;
}

SizeValue selectedCount(SizeValue capacity) {
  if (!capacity.selectionRate)
    return {capacity.value, false, capacity.profiled};
  return {int64_t(std::ceil(capacity.value * *capacity.selectionRate)), capacity.exact, true};
}

std::optional<SizeValue> mergeFlops(MergeSparseOp merge, SizeResolver &sizes) {
  if (auto capacity = sizes.of(merge.getIndices(), 0))
    return selectedCount(*capacity) * SizeValue{1 + merge.getMergeLevels()};
  return std::nullopt;
}

int64_t vectorInstructions(int64_t opsPerPoint, int64_t points, Bytes elemBytes, Bytes registerBytes) {
  return opsPerPoint * llvm::divideCeil(points * elemBytes, registerBytes);
}

LogicalResult addCoreWork(Operation *op, int64_t opsPerPoint, Bytes registerBytes, SizeResolver &sizes,
                          ComputeWork &work) {
  Bytes elemBytes = widestElementBytes(op);
  if (opsPerPoint == 0) {
    work.loadedBytes = *work.flops * elemBytes;
    work.instructions = vectorInstructions(1, *work.flops, elemBytes, registerBytes);
    return success();
  }
  SmallVector<Value> reads;
  if (auto compact = dyn_cast<CompactOp>(op)) {
    llvm::append_range(reads, compact.getIns());
  } else {
    auto linalgOp = cast<linalg::LinalgOp>(op);
    for (OpOperand &operand : op->getOpOperands())
      if (linalgOp.payloadUsesValueFromOperand(&operand))
        reads.push_back(operand.get());
  }
  for (Value read : reads) {
    std::optional<SizeValue> bytes = sizes.bytes(read);
    if (!bytes)
      return failure();
    work.loadedBytes += bytes->value;
  }
  work.instructions = vectorInstructions(opsPerPoint, *work.flops / opsPerPoint, elemBytes, registerBytes);
  return success();
}

void addScalarWork(Operation *op, UnitDemand &demand, const CsdModel &model) {
  ComputeWork &work = demand.compute;
  work.flops = work.flops.value_or(0) + 1;
  if (!model.unitSpec(demand.unit).core)
    return;
  ++work.instructions;
  if (auto load = dyn_cast<memref::LoadOp>(op))
    work.loadedBytes += elemByteWidth(load.getType());
}

void computeDemand(Event &event, SizeResolver &sizes, const CsdModel &model) {
  Operation *op = event.op;
  std::optional<SizeValue> flops;
  int64_t opsPerPoint = 0;
  SmallVector<int64_t> extents;
  auto linalgOp = dyn_cast<linalg::LinalgOp>(op);
  if (auto call = dyn_cast<CallExternalOp>(op)) {
    flops = externFlops(call, sizes);
  } else if (auto gather = dyn_cast<GatherOp>(op)) {
    auto shape = gather.getIterationShape([&](Value v, int64_t dim) { return sizes.of(v, dim); });
    flops = productOfSizes(shape);
  } else if (auto compact = dyn_cast<CompactOp>(op)) {
    opsPerPoint = 1 + flopsPerPoint(compact.getPayload().front());
    flops = productOfSizes({SizeValue{opsPerPoint}, sizes.elements(compact.getIns().front())});
  } else if (auto merge = dyn_cast<MergeSparseOp>(op)) {
    flops = mergeFlops(merge, sizes);
  } else {
    opsPerPoint = flopsPerPoint(*linalgOp.getBlock());
    SizeValue points{1};
    for (unsigned loop = 0; loop < linalgOp.getNumLoops(); ++loop) {
      auto extent = sizes.itersOf(linalgOp, loop);
      if (!extent) {
        event.sizeExactness = Multiplicity::unknown;
        return;
      }
      extents.push_back(extent->value);
      points = points * *extent;
    }
    flops = points * SizeValue{opsPerPoint};
    if (auto dense = op->getAttrOfType<IntegerAttr>(annot::kDenseOps))
      event.demand.compute.denseFlops = points.value * dense.getInt();
    else if (isDenseOp(op))
      event.demand.compute.denseFlops = flops->value;
  }
  if (!flops) {
    event.sizeExactness = Multiplicity::unknown;
    return;
  }
  ComputeWork &work = event.demand.compute;
  work.flops = flops->value;
  if (linalgOp && work.denseFlops > 0)
    work.matrix = matrixShapeOf(linalgOp, extents);
  event.sizeExactness = exactnessOf(*flops);
  const auto &core = model.unitSpec(event.demand.unit).core;
  if (core && failed(addCoreWork(op, opsPerPoint, core->registerBytes, sizes, work)))
    event.sizeExactness = Multiplicity::unknown;
}

void copyDemand(Event &event, SizeResolver &sizes) {
  Traffic &traffic = event.demand.bytes;
  for (OpOperand &operand : event.op->getOpOperands()) {
    Value buffer = operand.get();
    if (!isa<MemRefType>(buffer.getType()))
      continue;
    auto [read, write] = accessOf(operand);
    if (!read && !write)
      continue;
    auto size = sizes.bytes(buffer);
    if (!size) {
      event.sizeExactness = Multiplicity::unknown;
      continue;
    }
    event.sizeExactness = std::max(event.sizeExactness, exactnessOf(*size));
    auto space = memSpaceOf(buffer.getType());
    double &bytes = space && space->isLocal() ? traffic.local : traffic.slm;
    if (read)
      bytes += size->value;
    if (write) {
      bytes += size->value;
      event.bytes += size->value;
    }
  }
}

Bytes setBytes(Event &event, std::optional<SizeValue> size, double fraction = 1.0) {
  event.sizeExactness = size ? exactnessOf(*size) : Multiplicity::unknown;
  Bytes bytes = size ? size->value : 0;
  event.bytes = bytes * fraction;
  return bytes;
}

void setTransfer(Event &event, std::optional<SizeValue> size, double fraction = 1.0) {
  setBytes(event, size, fraction);
  Traffic &traffic = event.demand.bytes;
  traffic.slm = event.bytes;
  if (isa<SlotOp>(event.op))
    traffic.link = event.bytes;
  else
    traffic.local = event.bytes;
}

void dmaDemand(Event &event, DmaStartOp dma, SizeResolver &sizes, const CsdModel &model) {
  auto slm = dma.getSlmEnd();
  std::optional<SizeValue> bytes;
  double fraction = 1.0, nonempty = 1.0;
  if (Value scanned = dma.getSelectedFrom()) {
    if (auto rows = sizes.of(scanned)) {
      auto whole = sizes.of(viewRoot(slm), 0);
      bytes = bytesOf(*rows, slm.getType().getElementType());
      if (whole && whole->selectionRate) {
        bytes->profiled = true;
        fraction = *whole->selectionRate;
        nonempty = anySelectedProbability(fraction, rows->value);
      } else {
        bytes->exact = false;
      }
    }
  } else {
    bytes = sizes.bytes(slm);
  }
  setTransfer(event, bytes, fraction);
  const auto &local = model.unitSpec(dma.getLocalUnit()).local;
  if (!local)
    return;
  SmallVector<std::optional<SizeValue>> outerDimSizes;
  int64_t outerDims = dmaOuterRank(dma);
  for (int64_t dim = 0; dim < outerDims; ++dim)
    outerDimSizes.push_back(sizes.of(slm, dim));
  std::optional<SizeValue> descriptors = productOfSizes(outerDimSizes);
  int64_t numDescriptors = descriptors ? descriptors->value : 1;
  if (bytes && !bytes->value)
    nonempty = 0;
  event.demand.chargeDma(*local, numDescriptors, numDescriptors * nonempty);
}

std::optional<SizeValue> ftlPageCount(FlashReadOp read, SizeResolver &sizes, const CsdModel &model) {
  auto len = sizes.of(read.getLen());
  if (!len || !len->value)
    return len;
  int64_t page = pageElemsOf(model, read.getSource().getType().getElementType());
  auto start = sizes.of(read.getStart());
  bool known = start && start->exact;
  int64_t inset = known ? start->value % page : maxPageInset(read.getStart(), page);
  int64_t pages = llvm::divideCeilSigned(len->value + inset, page);
  bool exact = len->exact && (known || pages == llvm::divideCeilSigned(len->value, page));
  // A masked read stays within its page even when start and length have independent bounds.
  if (!exact) {
    if (auto capacity = sizes.bytes(read.getDest()))
      pages = std::min(pages, model.flash().pagesOf(capacity->value));
  }
  return SizeValue{pages, exact, len->profiled || (known && start->profiled)};
}

using EventSet = SmallVector<EventIdx, 2>;

bool addressedByLpn(PpnPartitionOp partition) {
  return llvm::any_of(partition.getPhys().getUsers(), [](Operation *user) {
    auto table = dyn_cast<PpnTranslateOp>(user);
    return table && table.getLpn();
  });
}

struct ReadAhead {
  PipelinedForOp loop;
  SizeResolver &sizes;
  const Flash &flash;
  bool usesLpn;
  int64_t lead = 0;
  int64_t sensedPages = 0;
  int64_t sensedPageLeads = 0;
  int64_t ftlDepth = 0, ftlPages = 0;
  EventSet reads;

  void addSense(Event &event) {
    auto op = cast<PpnSenseOp>(event.op);
    auto len = sizes.of(op.getLen());
    if (!len) {
      event.sizeExactness = Multiplicity::unknown;
      return;
    }
    int64_t pages = flash.pagesOf(bytesOf(*len, op.getElemType()).value);
    sensedPages += pages;
    sensedPageLeads += pages * lead;
  }

  FlashDemand::Pattern accessPattern(Value start, const FlashDemand &access) {
    if (usesLpn)
      return FlashDemand::Pattern::irregular;
    BackwardSliceOptions inside([&](Operation *op) { return loop->isProperAncestor(op); });
    inside.inclusive = true;
    inside.omitBlockArguments = true;
    SetVector<Operation *> address;
    if (failed(getBackwardSlice(start, &address, inside)))
      return FlashDemand::Pattern::irregular;
    SmallPtrSet<Value, 8> varying;
    auto changes = [&](Value v) { return isa<BlockArgument>(v) ? definedWithin(v, loop) : varying.contains(v); };
    for (Operation *op : address) {
      auto inputs = llvm::count_if(op->getOperands(), changes);
      if (!inputs)
        continue;
      if (!isEffectFreeLeafOp(op) || (inputs > 1 && !isa<arith::AddIOp, arith::SubIOp>(op)))
        return FlashDemand::Pattern::irregular;
      varying.insert_range(op->getResults());
    }
    if (!changes(start) && access.pages < access.diesPerGroup(flash))
      return FlashDemand::Pattern::fixed;
    return FlashDemand::Pattern::strided;
  }

  void addRead(EventIdx idx, Event &event) {
    reads.push_back(idx);
    FlashDemand &read = event.demand.flash;
    read.pattern = accessPattern(cast<FlashTransferOpInterface>(event.op).getStart(), read);
    read.prefetchDepth = lead;
    if (!read.direct) {
      ftlDepth += lead;
      ftlPages += lead * read.pagesInFlight;
    }
  }

  void finish(cost::ExecutionGraph &graph) const {
    for (EventIdx idx : reads) {
      FlashDemand &read = graph.events[idx].demand.flash;
      if (read.direct) {
        read.pagesInFlight = std::max<int64_t>(
            sensedPageLeads - sensedPages * read.prefetchDepth, 1);
        continue;
      }
      read.prefetchDepth = std::min<int64_t>(ftlDepth, flash.ftlQueueDepth);
      read.pagesInFlight = ftlPages;
      if (ftlDepth > read.prefetchDepth)
        read.pagesInFlight = ftlPages * read.prefetchDepth / ftlDepth;
    }
  }
};

class GraphExtractor {
public:
  GraphExtractor(ProgramOp program, const CsdModel &model);

  cost::ExecutionGraph run();

private:
  RegionIdx addRegion(cost::Region::Kind regionKind, Operation *op, std::optional<RegionIdx> parent,
                      Multiplicity multiplicity, std::optional<cost::GuardBranch> branch = std::nullopt);
  Event &addEvent(Event::Kind kind, Operation *op, RegionIdx region, EventSet &frontier);
  void visitBlock(Block &block, RegionIdx region, EventSet &frontier);
  void visitFor(Operation *op, LoopBounds bounds, RegionIdx parent, EventSet &frontier);
  void flashDemand(Event &event, FlashTransferOpInterface read);
  double meanPages(FlashReadOp read, SizeValue pages, Multiplicity iters);
  void visitWait(AsyncWaitOpInterface wait, RegionIdx region, EventSet &frontier);
  void visitAwait(AwaitKernelOp await, RegionIdx region, EventSet &frontier);
  void addChoice(StringAttr key) {
    auto probability = key ? lookupOptional(profile.condProbs, key.getValue().str()) : std::nullopt;
    executionGraph.guards.push_back({cost::Guard::choice, probability});
  }
  void visitIf(scf::IfOp guard, RegionIdx region, EventSet &frontier);
  void visitLaunch(DispatchKernelOp dispatch, RegionIdx parent, EventSet &frontier);

  std::optional<double> condPageSelectedShare(scf::IfOp guard);
  std::optional<int64_t> prefixRows(Value upperBound);

  const CsdModel &model;
  const Profile &profile;
  SizeResolver sizeValues;
  SymbolTableCollection symbols;
  SymbolUserMap slotUsers;
  DenseMap<Value, unsigned> guardIds;
  llvm::SmallMapVector<DispatchKernelOp, EventSet, 4> pendingLaunches;
  ReadAhead *ahead = nullptr;
  int64_t loopIters = 1;
  DenseMap<Operation *, EventIdx> inFlight;
  cost::ExecutionGraph executionGraph;
};

GraphExtractor::GraphExtractor(ProgramOp program, const CsdModel &model)
    : model(model), profile(lookupProfile(program.getContext())), sizeValues(profile),
      slotUsers(symbols, program), executionGraph{program} {}

RegionIdx
GraphExtractor::addRegion(cost::Region::Kind regionKind, Operation *op, std::optional<RegionIdx> parent,
                          Multiplicity multiplicity, std::optional<cost::GuardBranch> branch) {
  cost::Region region{regionKind, op, parent, multiplicity, branch};
  if (parent) {
    const auto &outer = executionGraph.regions[*parent];
    if (multiplicity.exactness == Multiplicity::unknown && outer.isReached())
      executionGraph.unknownRegions.push_back(executionGraph.regions.size());
    region.total = outer.total;
    region.share = outer.share;
    region.unit = outer.unit;
    region.numWorkers = outer.numWorkers;
    region.pipelinedIn = outer.pipelinedIn;
  } else {
    region.unit = cast<TaskOp>(op).getComputeUnit();
  }
  if (branch) {
    const auto &guard = executionGraph.guards[branch->guard];
    if (!guard.needsChoice())
      region.share *= *guard.fractionOf(branch->side);
  } else {
    region.total *= multiplicity;
  }
  if (isa<PipelinedForOp>(op) && !region.pipelinedIn)
    region.pipelinedIn = executionGraph.regions.size();
  executionGraph.regions.push_back(region);
  return executionGraph.regions.size() - 1;
}

Event &GraphExtractor::addEvent(Event::Kind kind, Operation *op, RegionIdx region, EventSet &frontier) {
  EventIdx idx = executionGraph.events.size();
  Event &event = executionGraph.events.emplace_back(Event{kind, op, region});
  const auto &scope = executionGraph.regions[region];
  bool control = kind == Event::compute && !scope.numWorkers;
  event.demand.unit = control ? model.controlUnit() : scope.unit;
  bool async = isa<AsyncTransferOpInterface>(op);
  if (async)
    inFlight[op] = idx;
  if (async || kind == Event::sense) {
    event.after = frontier;
  } else {
    event.after = std::move(frontier);
    frontier.assign(1, idx);
  }
  return event;
}

std::optional<double> GraphExtractor::condPageSelectedShare(scf::IfOp guard) {
  auto selection = guard.getCondition().getDefiningOp<CondPageSelectedOp>();
  if (!selection)
    return std::nullopt;
  auto rows = sizeValues.slotDimSize(selection.getSlotOp(), 0, slotUsers);
  if (!rows || !rows->selectionRate)
    return std::nullopt;
  return anySelectedProbability(*rows->selectionRate, selection.getRows());
}

std::optional<int64_t> GraphExtractor::prefixRows(Value upperBound) {
  Operation *minOp = upperBound.getDefiningOp();
  if (!minOp)
    return std::nullopt;
  if (auto affineMin = dyn_cast<affine::AffineMinOp>(minOp)) {
    if (!llvm::all_of(affineMin.getMap().getResults(), [](AffineExpr result) {
          return isa<AffineDimExpr, AffineSymbolExpr>(result);
        }))
      return std::nullopt;
  } else if (!isa<arith::MinSIOp, arith::MinUIOp>(minOp)) {
    return std::nullopt;
  }
  bool external = false;
  std::optional<SizeValue> capacity;
  for (Value side : minOp->getOperands()) {
    if (auto clamp = side.getDefiningOp<arith::MaxSIOp>(); clamp && matchPattern(clamp.getRhs(), m_Zero()))
      side = clamp.getLhs();
    if (skipIndexCasts(side).getDefiningOp<CallExternalOp>())
      external = true;
    else if (std::optional<SizeValue> bound = sizeValues.of(side); bound && bound->selectionRate)
      capacity = bound;
  }
  if (!external || !capacity)
    return std::nullopt;
  return selectedCount(*capacity).value;
}

bool hasOnlyMemoryCost(Operation *op) {
  if (isa<memref::CopyOp>(op))
    return true;
  auto linalgOp = dyn_cast<linalg::LinalgOp>(op);
  return linalgOp && linalgOp.hasPureBufferSemantics() && linalgOp.getBlock()->without_terminator().empty();
}

double GraphExtractor::meanPages(FlashReadOp read, SizeValue pages, Multiplicity iters) {
  auto loop = dyn_cast<PipelinedForOp>(read->getParentOp());
  if (pages.exact || !loop || iters.count <= 1 || iters.exactness == Multiplicity::bounded)
    return pages.value;
  auto lower = sizeValues.of(loop.getLowerBound());
  if (!lower || !lower->exact)
    return pages.value;
  auto scope = sizeValues.scope();
  int64_t last = lower->value + (iters.count - 1) * sizeValues.of(loop.getStep())->value;
  sizeValues.bind(loop.getInductionVar(read->getParentRegion()->getRegionNumber()), last, last, true);
  auto tail = ftlPageCount(read, sizeValues, model);
  return tail ? pages.value + double(tail->value - pages.value) / iters.count : pages.value;
}

void GraphExtractor::flashDemand(Event &event, FlashTransferOpInterface read) {
  FlashDemand &access = event.demand.flash;
  Traffic &traffic = event.demand.bytes;
  access.reads = access.prefetchDepth = 1;
  if (auto ftl = dyn_cast<FlashReadOp>(event.op)) {
    auto pages = ftlPageCount(ftl, sizeValues, model);
    event.sizeExactness = pages ? exactnessOf(*pages) : Multiplicity::unknown;
    if (!pages)
      return;
    access.pagesInFlight = pages->value;
    access.pages = meanPages(ftl, *pages, executionGraph.regions[event.region].local);
    event.bytes = access.pages * model.flash().pageBytes;
    traffic.flash = traffic.slm = event.bytes;
    return;
  }
  access.direct = true;
  ++event.demand.compute.flashCalls;
  auto bytes = llvm::transformOptional(sizeValues.of(read.getLen()), [&](SizeValue len) {
    return bytesOf(len, read.getDest().getType().getElementType());
  });
  Bytes size = setBytes(event, bytes);
  traffic.flash = traffic.local = size;
  access.pages = model.flash().pagesOf(size);
  access.pagesInFlight = 1;
}

void GraphExtractor::visitBlock(Block &block, RegionIdx region, EventSet &frontier) {
  size_t firstEvent = executionGraph.events.size();
  std::optional<size_t> scalarEnd;
  for (Operation &op : block) {
    auto emit = [&](Event::Kind kind) -> Event & { return addEvent(kind, &op, region, frontier); };
    if (isa<PpnSenseOp>(op)) {
      Event &event = emit(Event::sense);
      ++event.demand.compute.flashCalls;
      if (ahead)
        ahead->addSense(event);
    } else if (auto read = dyn_cast<FlashTransferOpInterface>(&op)) {
      Event &event = emit(Event::flash);
      flashDemand(event, read);
      if (ahead)
        ahead->addRead(executionGraph.events.size() - 1, event);
    } else if (auto dma = dyn_cast<DmaStartOp>(&op)) {
      Event &event = emit(Event::transfer);
      dmaDemand(event, dma, sizeValues, model);
      if (ahead)
        event.lead = ahead->lead;
    } else if (auto wait = dyn_cast<AsyncWaitOpInterface>(&op)) {
      visitWait(wait, region, frontier);
    } else if (hasOnlyMemoryCost(&op)) {
      copyDemand(emit(Event::copy), sizeValues);
    } else if (isComputeOp(&op)) {
      computeDemand(emit(Event::compute), sizeValues, model);
    } else if (isScalarCompute(&op)) {
      if (scalarEnd != executionGraph.events.size()) {
        emit(Event::compute);
        scalarEnd = executionGraph.events.size();
      }
      addScalarWork(&op, executionGraph.events.back().demand, model);
    } else if (auto dispatch = dyn_cast<DispatchKernelOp>(&op)) {
      visitLaunch(dispatch, region, frontier);
    } else if (auto await = dyn_cast<AwaitKernelOp>(&op)) {
      visitAwait(await, region, frontier);
    } else if (auto bounds = sequentialLoopBounds(&op)) {
      visitFor(&op, *bounds, region, frontier);
    } else if (auto guard = dyn_cast<scf::IfOp>(&op)) {
      visitIf(guard, region, frontier);
    } else if (op.getNumRegions()) {
      RegionIdx inner = region;
      if (isa<LoopLikeOpInterface>(op))
        inner = addRegion(cost::Region::loop, &op, region, {1, Multiplicity::unknown});
      for (mlir::Region &nested : op.getRegions())
        for (Block &body : nested)
          visitBlock(body, inner, frontier);
    }
  }
  executionGraph.regions[region].hasEvents |= executionGraph.events.size() != firstEvent;
}

void GraphExtractor::visitWait(AsyncWaitOpInterface wait, RegionIdx region, EventSet &frontier) {
  Event &event = addEvent(Event::complete, wait, region, frontier);
  if (isa<PpnWaitOp>(event.op))
    ++event.demand.compute.flashCalls;
  else if (isa<DmaWaitOp>(event.op))
    ++event.demand.compute.dmaCalls;
  auto &after = event.after;
  size_t firstIssue = after.size();
  for (Operation *issue : transfersFor(wait)) {
    auto found = inFlight.find(issue);
    if (found != inFlight.end()) {
      executionGraph.events[found->second].hasWait = true;
      after.push_back(found->second);
      inFlight.erase(found);
    }
  }
  llvm::sort(after.begin() + firstIssue, after.end());
}

void GraphExtractor::visitAwait(AwaitKernelOp await, RegionIdx region, EventSet &frontier) {
  Event &done = addEvent(Event::complete, await, region, frontier);
  auto launch = pendingLaunches.find(await.getDispatchOp());
  if (launch == pendingLaunches.end())
    return;
  for (EventIdx end : launch->second)
    if (!llvm::is_contained(done.after, end))
      done.after.push_back(end);
  pendingLaunches.erase(launch);
}

void GraphExtractor::visitIf(scf::IfOp guard, RegionIdx region, EventSet &frontier) {
  auto condPeriod = guard.getCondition().getDefiningOp<CondPeriodOp>();
  std::optional<SizeValue> decided;
  StringAttr conditionalKey = conditionalKeyOf(guard.getCondition());
  if (!condPeriod && !conditionalKey)
    decided = sizeValues.of(guard.getCondition());
  if (decided && decided->exact) {
    mlir::Region &branch = decided->value ? guard.getThenRegion() : guard.getElseRegion();
    if (!branch.empty())
      visitBlock(branch.front(), region, frontier);
    return;
  }
  std::optional<double> share;
  if (condPeriod)
    share = loopIters > 0 ? double(llvm::divideCeil(loopIters, condPeriod.getPeriod())) / double(loopIters)
                          : 1.0;
  else
    share = condPageSelectedShare(guard);
  unsigned guardIdx = executionGraph.guards.size();
  if (share) {
    executionGraph.guards.push_back({cost::Guard::rate, share});
  } else {
    auto [it, added] = guardIds.try_emplace(guard.getCondition(), guardIdx);
    if (added)
      addChoice(conditionalKey);
    guardIdx = it->second;
  }
  llvm::SmallSetVector<EventIdx, 4> branchEnds;
  for (auto [idx, branch] : llvm::enumerate(guard->getRegions())) {
    EventSet branchFrontier = frontier;
    if (!branch.empty()) {
      RegionIdx inner = addRegion(cost::Region::branch, guard, region, {1, Multiplicity::bounded},
                                  cost::GuardBranch{guardIdx, GuardSide(idx)});
      visitBlock(branch.front(), inner, branchFrontier);
    }
    branchEnds.insert(branchFrontier.begin(), branchFrontier.end());
  }
  frontier.assign(branchEnds.begin(), branchEnds.end());
}

void GraphExtractor::visitFor(Operation *op, LoopBounds bounds, RegionIdx parent, EventSet &frontier) {
  // Only the cost model assumes balanced channels.
  auto sizes = sizeValues.scope();
  int64_t workerPages = 0;
  if (auto segment = bounds.lower.getDefiningOp<WorkerSegmentOp>()) {
    auto partition = sizeValues.partitionOf(segment);
    auto pages = partition ? sizeValues.of(partition.getPhys(), 0) : std::nullopt;
    if (pages) {
      workerPages = llvm::divideCeil(pages->value, partition.getNumWorkers());
      sizeValues.bind(segment.getBegin(), 0, 0, true);
      sizeValues.bind(segment.getEnd(), workerPages, workerPages, true);
    }
  }
  if (std::optional<int64_t> rows = prefixRows(bounds.upper))
    sizeValues.bind(bounds.upper, *rows, *rows, true);
  std::optional<SizeValue> iters = sizeValues.itersOf(bounds);
  Multiplicity multiplicity{1, Multiplicity::unknown};
  if (iters)
    multiplicity = {iters->value, exactnessOf(*iters)};
  RegionIdx region = addRegion(cost::Region::loop, op, parent, multiplicity);
  llvm::SaveAndRestore<int64_t> iterations(loopIters, multiplicity.count);
  llvm::SaveAndRestore<ReadAhead *> scope(ahead, nullptr);
  if (auto outer = dyn_cast<scf::ForOp>(op)) {
    if (workerPages && multiplicity.count > 1) {
      // Charge the average window length, including the short final window.
      int64_t first = workerPages - llvm::divideCeil(workerPages, multiplicity.count);
      sizeValues.bind(outer.getInductionVar(), first, first, true);
    }
    visitBlock(*outer.getBody(), region, frontier);
    return;
  }
  auto pipeline = cast<PipelinedForOp>(op);
  auto outer = scf::getForInductionVarOwner(bounds.lower);
  auto segment = (outer ? outer.getLowerBound() : bounds.lower).getDefiningOp<WorkerSegmentOp>();
  PpnPartitionOp partition = segment ? sizeValues.partitionOf(segment) : nullptr;
  ReadAhead window{pipeline, sizeValues, model.flash(), partition && addressedByLpn(partition)};
  for (auto [stage, lead] : llvm::zip(pipeline.getStages(), pipeline.getLeads())) {
    window.lead = lead;
    ahead = lead ? &window : nullptr;
    visitBlock(stage.front(), region, frontier);
  }
  window.finish(executionGraph);
}

void GraphExtractor::visitLaunch(DispatchKernelOp dispatch, RegionIdx parent, EventSet &frontier) {
  auto kernelOf = [&](DispatchKernelOp op) {
    return symbols.lookupSymbolIn<KernelOp>(executionGraph.program, op.getKernelAttr());
  };
  KernelOp kernel = kernelOf(dispatch);
  ComputeUnit unit = kernel.getUnit();
  Event &launchEvent = addEvent(Event::launch, dispatch, parent, frontier);
  int64_t numWorkers = dispatch.getSubmitCount();
  launchEvent.demand.fixedTime = double(numWorkers) * model.unitSpec(unit).launchOverhead;
  Multiplicity workerMultiplicity{numWorkers, Multiplicity::exact};
  RegionIdx region = addRegion(cost::Region::launch, dispatch, parent, workerMultiplicity);
  executionGraph.regions[region].numWorkers = numWorkers;
  executionGraph.regions[region].unit = unit;
  EventSet workerFrontier = frontier;
  for (auto &[earlier, ends] : llvm::reverse(pendingLaunches))
    if (kernelOf(earlier).getUnit() == unit) {
      llvm::append_range(workerFrontier, ends);
      break;
    }
  {
    sizeValues.bindKernel(kernel, dispatch);
    llvm::SaveAndRestore<int64_t> iterations(loopIters, 1);
    llvm::SaveAndRestore<ReadAhead *> aheadScope(ahead, nullptr);
    llvm::SaveAndRestore<decltype(guardIds)> guardScope(guardIds, decltype(guardIds)());
    llvm::SaveAndRestore<decltype(inFlight)> inFlightScope(inFlight, decltype(inFlight)());
    auto worker = sizeValues.scope();
    if (Value id = kernel.getWorkerArgument())
      sizeValues.bind(id, 0, numWorkers - 1, false);
    if (const auto &local = model.unitSpec(unit).local) {
      Bytes record = kernel_abi::RecordLayout(dispatch.getOperandTypes()).bytes;
      Event &recordEvent = addEvent(Event::transfer, dispatch, region, workerFrontier);
      setTransfer(recordEvent, SizeValue{record});
      recordEvent.demand.chargeDma(*local, 2, 1);
    }
    visitBlock(*kernel.getBody(), region, workerFrontier);
    auto pending = workerFrontier.size();
    llvm::append_range(workerFrontier, llvm::make_second_range(inFlight));
    llvm::sort(workerFrontier.begin() + pending, workerFrontier.end());
  }
  pendingLaunches.try_emplace(dispatch, std::move(workerFrontier));
}

cost::ExecutionGraph GraphExtractor::run() {
  TaskGraph graph = deriveTaskGraph(executionGraph.program, slotUsers);
  executionGraph.taskOrder = std::move(graph.topologicalOrder);
  DenseMap<std::pair<Attribute, Attribute>, unsigned> predicates;
  for (auto &[task, predecessors] : graph.predecessors) {
    FlatSymbolRefAttr predicate = task.getCondSlotAttr();
    std::optional<cost::GuardBranch> guardBranch;
    if (predicate) {
      StringAttr conditionalKey = task.getConditionalKeyAttr();
      auto [guard, added] = predicates.try_emplace({predicate, conditionalKey}, executionGraph.guards.size());
      if (added)
        addChoice(conditionalKey);
      GuardSide branch = task.getCondExpectedAttr().getValue() ? 0 : 1;
      guardBranch = cost::GuardBranch{guard->second, branch};
    }
    RegionIdx region = addRegion(cost::Region::task, task, std::nullopt,
                                 {1, predicate ? Multiplicity::bounded : Multiplicity::exact}, guardBranch);
    EventSet frontier;
    guardIds.clear();
    pendingLaunches.clear();
    inFlight.clear();
    EventIdx begin = executionGraph.events.size();
    auto hostTransfers = [&](SlotRole role) {
      for (SlotOp slot : executionGraph.program.getOps<SlotOp>())
        if (slot.getRole() == role)
          setTransfer(addEvent(Event::transfer, slot, region, frontier), sizeValues.bytes(slot, slotUsers));
    };
    if (task.getEntry())
      hostTransfers(SlotRole::host_input);
    visitBlock(*task.getBody(), region, frontier);
    if (task.getExit())
      hostTransfers(SlotRole::host_result);
    auto events = llvm::seq<EventIdx>(begin, executionGraph.events.size());
    executionGraph.tasks.push_back({region, std::move(predecessors), events});
  }
  for (auto [idx, event] : llvm::enumerate(executionGraph.events))
    if (event.sizeExactness == Multiplicity::unknown && executionGraph.regions[event.region].isReached())
      executionGraph.unsizedEvents.push_back(idx);
  return std::move(executionGraph);
}

}

cost::ExecutionGraph mlir::epic::extractExecutionGraph(ProgramOp program, const CsdModel &model) {
  return GraphExtractor(program, model).run();
}
