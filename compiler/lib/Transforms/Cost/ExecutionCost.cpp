// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "ExecutionCost.h"
#include "ExecutionGraph.h"

#include "Analysis/CandidateDiagnostics.h"
#include "Epic/Profile.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/Path.h"

#include <cmath>

using namespace mlir;
using namespace mlir::epic;
using namespace mlir::epic::cost;

namespace {

EstimatedSeconds arrayTime(const MatrixShape &shape, const SystolicArray &array, double denseRate) {
  int64_t edge = array.edge;
  int64_t outputBlocks = shape.batch * llvm::divideCeil(shape.rows, edge) *
                         llvm::divideCeil(shape.cols, edge);
  int64_t innerBlocks = llvm::divideCeil(shape.inner, edge);
  double cycles = double(shape.repeats) * double(edge) * double(innerBlocks) *
                  double(llvm::divideCeil(outputBlocks, array.count));
  double opsPerCycle = 2.0 * double(array.count * edge * edge);
  return cycles * opsPerCycle / denseRate;
}

int64_t reachableResources(const FlashDemand &read, int64_t poolSize) {
  if (read.pattern != FlashDemand::Pattern::fixed)
    return poolSize;
  return std::min<int64_t>(poolSize, std::ceil(read.pages / read.reads));
}

double busiestDieRounds(const CsdModel &model, const PartCost &cost, int64_t groups) {
  const FlashDemand &read = cost.demand.flash;
  double numDies = read.diesPerGroup(model.flash());
  double pages = read.pages;
  double inFlightPages = std::min(double(read.pagesInFlight * cost.numWorkers), pages) / groups;
  double pagesPerRead = pages / double(read.reads);
  double reads = std::max(inFlightPages / pagesPerRead, 1.0);
  double p = std::min(pagesPerRead / numDies, 1.0);
  double busyDies = inFlightPages / (1.0 + (reads - 1.0) * std::max(p, std::sqrt(p) / 5.0));
  busyDies = std::min(busyDies, read.direct ? 0.6 * numDies : numDies);
  double share = p / groups;
  double mean = share * double(read.reads);
  double busiestDie = mean + std::sqrt(-2.0 * mean * std::log(share));
  return std::max(pages / (groups * busyDies), busiestDie);
}

void flashTimes(const CsdModel &model, PartCost &cost) {
  const UnitDemand &demand = cost.demand;
  PhaseTimes &times = cost.times;
  int64_t numWorkers = cost.numWorkers;
  const FlashDemand &read = demand.flash;
  const Flash &flash = model.flash();
  int64_t groups = read.direct ? numWorkers : 1;
  int64_t pages = std::llround(read.pages);
  int64_t inFlight = read.pagesInFlight * numWorkers;
  auto busyResources = [&](int64_t perGroup) {
    return std::min({groups * reachableResources(read, perGroup), inFlight, pages});
  };
  int64_t busyDies = busyResources(read.diesPerGroup(flash));
  int64_t busyChannels = busyResources(read.channelsPerGroup(flash));
  double rounds = read.pattern != FlashDemand::Pattern::irregular
                      ? double(pages) / double(busyDies)
                      : busiestDieRounds(model, cost, groups);
  EstimatedSeconds sense = rounds * flash.readLatency;
  if (!read.direct && flash.ftlReadOverhead) {
    int64_t reads = std::min(read.prefetchDepth * numWorkers, read.reads);
    sense += double(read.reads) / double(reads) * flash.ftlReadOverhead;
  }
  double bandwidth = flash.bandwidthPerChannel * double(busyChannels);
  if (!read.direct)
    bandwidth = std::min(bandwidth, model.slmBandwidth());
  times.dataOut = demand.bytes.flash / bandwidth +
                  double(pages) * flash.commandOverhead / double(busyChannels);
  times.flash =
      std::max(sense, times.dataOut) + std::min(sense, times.dataOut) / rounds;
  if (read.pattern == FlashDemand::Pattern::strided) {
    cost.busyDiesPerChannel = llvm::divideCeil(busyDies, groups * read.channelsPerGroup(flash));
    times.sense = sense;
  } else {
    cost.busyDiesPerChannel = flash.diesPerChannel;
    times.sense = double(pages) * flash.readLatency / double(groups * read.diesPerGroup(flash));
  }
}

void phaseTimes(const CsdModel &model, PartCost &cost) {
  const UnitDemand &demand = cost.demand;
  ComputeUnit unit = demand.unit;
  PhaseTimes &times = cost.times;
  int64_t numWorkers = cost.numWorkers;
  if (demand.bytes.flash > 0)
    flashTimes(model, cost);

  times.fixedTime = demand.fixedTime / double(numWorkers);
  times.link = demand.bytes.link / model.linkBandwidth();
  times.slm = demand.bytes.slm / model.slmBandwidth();
  if (const auto &local = model.unitSpec(unit).local; local && demand.bytes.local > 0)
    times.local = demand.bytes.local / (local->bandwidth * double(numWorkers));

  const ComputeWork &work = demand.compute;
  if (const auto &core = model.unitSpec(unit).core) {
    EstimatedSeconds seconds = work.loadedBytes * core->loadByte + work.instructions * core->instruction +
                               work.flashCalls * core->flashCall + work.dmaCalls * core->dmaCall;
    times.compute = seconds / double(numWorkers);
    return;
  }
  if (!work.flops)
    return;
  int64_t vectorFlops = *work.flops - work.denseFlops;
  double denseRate = model.denseThroughput(unit) * double(numWorkers);
  double vectorRate = model.vectorThroughput(unit) * double(numWorkers);

  const std::optional<SystolicArray> &array = model.unitSpec(unit).systolicArray;
  EstimatedSeconds dense = double(work.denseFlops) / denseRate;
  if (work.matrix && array) {
    const MatrixShape &shape = *work.matrix;
    dense = shape.rows == 1 || shape.cols == 1
                ? double(work.denseFlops) / vectorRate
                : arrayTime(shape, *array, denseRate);
  }
  times.compute = dense + double(vectorFlops) / vectorRate;
}

EstimatedSeconds transferTime(const PhaseTimes &times) {
  return times.fixedTime + std::max({times.flash, times.link, times.slm, times.local});
}

EstimatedSeconds
nodeTime(std::optional<int64_t> pipelineIters, EstimatedSeconds fillTime, EstimatedSeconds longestBusyTime) {
  if (!pipelineIters)
    return fillTime;
  if (*pipelineIters == 0)
    return 0.0;
  double iters = double(*pipelineIters);
  return (fillTime + (iters - 1.0) * longestBusyTime) / iters;
}

EstimatedSeconds dataTime(const PhaseTimes &times) {
  return std::max({times.dataOut, times.link, times.slm, times.local});
}

EstimatedSeconds perIter(EstimatedSeconds seconds, double numIterations) {
  return numIterations == 0.0 ? 0.0 : seconds / numIterations;
}

EstimatedSeconds coreHoldOf(ArrayRef<PartCost> parts, ComputeUnit unit, ArrayRef<Event> events) {
  int64_t maxLead = 0;
  for (const PartCost &part : parts)
    maxLead = std::max(maxLead, events[part.event].lead);
  // A prefetched DMA is consumed in iteration issue + lead.
  llvm::SmallDenseMap<std::pair<EventIdx, int64_t>, EstimatedSeconds, 8> ready;
  EstimatedSeconds core = 0.0, dma = 0.0, passStart = 0.0;
  for (int64_t pass = 0; pass < maxLead + 2; ++pass) {
    passStart = core;
    for (const PartCost &part : parts) {
      if (part.demand.unit != unit)
        continue;
      const Event &event = events[part.event];
      const PhaseTimes &times = part.times;
      if (event.kind == Event::transfer) {
        dma = std::max(core, dma) + times.fixedTime + dataTime(times);
        if (!event.hasWait) {
          core = std::max(core + times.compute, dma);
          continue;
        }
        ready[{part.event, pass + event.lead}] = dma;
      } else if (event.kind == Event::complete) {
        for (EventIdx issue : event.after)
          core = std::max(core, ready.lookup({issue, pass}));
      }
      core += times.compute;
    }
  }
  return core - passStart;
}

PhaseTimes costNode(const CsdModel &model, ScheduleNode &node, ArrayRef<Event> events) {
  double iters = double(node.pipelineIters.value_or(1));
  PhaseTimes busy;
  EstimatedSeconds fill = 0;
  for (PartCost &partCost : node.parts) {
    const UnitDemand &part = partCost.demand;
    phaseTimes(model, partCost);
    PhaseTimes &p = partCost.times;
    scaleFields(p, partCost.executions);
    partCost.start = perIter(fill, iters);
    EstimatedSeconds transfer = transferTime(p);
    EstimatedSeconds move = perIter(transfer, iters);
    partCost.dataAt = partCost.start + (move - perIter(dataTime(p), iters));
    fill += transfer + p.compute;
    addScaled(busy, p);
    auto it = llvm::find_if(node.cores, [&](const auto &use) { return use.unit == part.unit; });
    auto &core = it != node.cores.end() ? *it : node.cores.emplace_back(ScheduleNode::CoreUse{part.unit, 0});
    core.workers = std::max(core.workers, unsigned(partCost.numWorkers));
    core.pinned |= node.pipelineIters && partCost.readsDedicatedChannel();
    if (p.compute > 0 && !core.compute)
      core.offset = partCost.start + move;
    core.compute += p.compute;
    core.local += p.local;
    if (p.fixedTime > 0)
      core.dma += p.fixedTime + dataTime(p);
  }
  // Units run concurrently. Only shared resources sum across units.
  busy.compute = busy.local = 0;
  EstimatedSeconds engine = 0;
  for (auto &core : node.cores) {
    busy.compute = std::max(busy.compute, core.compute);
    busy.local = std::max(busy.local, core.local);
    if (node.isKernel && node.pipelineIters && model.hasLocalMem(core.unit))
      core.dma = coreHoldOf(node.parts, core.unit, events);
    engine = std::max(engine, core.dma);
  }
  // Setup time is included in both fill time and engine occupancy.
  auto bottleneck = std::max({busy.sense, busy.flash, dataTime(busy), busy.compute, engine});
  node.duration = nodeTime(node.pipelineIters, fill, bottleneck);
  return busy;
}

void addDemand(ScheduleNode &node, const ExecutionGraph &graph, EventIdx idx) {
  const Event &event = graph.events[idx];
  const auto &state = graph.regions[event.region];
  node.exactness = std::max({node.exactness, state.total.exactness, event.sizeExactness});
  int64_t workers = state.numWorkers.value_or(1);
  int64_t scale;
  double executions;
  if (state.pipelinedIn) {
    const auto &owner = graph.regions[*state.pipelinedIn];
    int64_t runs = graph.regions[*owner.parent].total.count / owner.numWorkers.value_or(1);
    executions = double(runs) * state.share;
    scale = runs > 0 ? state.total.count / runs : 0;
  } else {
    scale = workers;
    executions = double(state.total.count) * state.share / double(workers);
  }
  const UnitDemand &demand = event.demand;
  if (state.pipelinedIn && demand.bytes.flash > 0 && scale > 0) {
    for (PartCost &part : node.parts) {
      UnitDemand &other = part.demand;
      if (other.bytes.flash > 0 && part.executions == executions && part.numWorkers == workers &&
          other.unit == demand.unit && other.flash.direct == demand.flash.direct &&
          other.flash.pattern == demand.flash.pattern) {
        other.mergeRead(demand, scale);
        return;
      }
    }
  }
  auto &part = node.parts.emplace_back(idx, demand, workers, executions);
  part.demand.scale(scale);
}

RuntimeEstimate scheduleGraph(const ExecutionGraph &graph, const CsdModel &model,
                              ArrayRef<GuardSide> guardSides, bool breakdown) {
  SmallVector<ScheduleNode, 0> nodes;
  nodes.reserve(graph.events.size());
  SmallVector<std::optional<unsigned>> nodeOf(graph.events.size());
  SmallVector<SmallVector<unsigned, 2>> taskEnds(graph.tasks.size());
  std::optional<RegionIdx> currentLoop;
  auto addEdge = [&](unsigned from, unsigned to) {
    auto &succs = nodes[from].succs;
    if (!llvm::is_contained(succs, to)) {
      succs.push_back(to);
      ++nodes[to].pendingPreds;
    }
  };
  llvm::SmallBitVector active;
  if (!guardSides.empty()) {
    for (const auto &region : graph.regions) {
      bool run = region.share > 0 && (!region.parent || active.test(*region.parent));
      if (auto branch = region.guardBranch)
        if (graph.guards[branch->guard].needsChoice())
          run &= guardSides[branch->guard] == branch->side;
      active.push_back(run);
    }
  }
  for (int64_t id : graph.taskOrder) {
    const TaskNode &task = graph.tasks[id];
    unsigned begin = nodes.size();
    for (EventIdx idx : task.events) {
      const Event &event = graph.events[idx];
      const auto &state = graph.regions[event.region];
      if (!active.empty() && !active.test(event.region))
        continue;
      if (!state.pipelinedIn || currentLoop != state.pipelinedIn) {
        currentLoop = state.pipelinedIn;
        const auto &owner = graph.regions[currentLoop.value_or(event.region)];
        ScheduleNode &node = nodes.emplace_back();
        node.isKernel = owner.numWorkers.has_value();
        if (currentLoop)
          node.pipelineIters = owner.local.count;
      }
      unsigned pos = nodes.size() - 1;
      nodeOf[idx] = pos;
      addDemand(nodes.back(), graph, idx);
      for (EventIdx before : event.after)
        if (auto from = nodeOf[before]; from && *from != pos)
          addEdge(*from, pos);
    }
    llvm::SmallSetVector<unsigned, 2> incoming;
    for (int64_t pred : task.after)
      incoming.insert_range(taskEnds[pred]);
    auto &ends = taskEnds[id];
    if (begin == nodes.size())
      ends = incoming.takeVector();
    for (unsigned i = begin; i < nodes.size(); ++i) {
      if (!nodes[i].pendingPreds)
        for (unsigned pred : incoming)
          addEdge(pred, i);
      if (nodes[i].succs.empty())
        ends.push_back(i);
    }
  }
  RuntimeEstimate result;
  for (ScheduleNode &node : llvm::reverse(nodes)) {
    PhaseTimes busy = costNode(model, node, graph.events);
    for (unsigned succ : node.succs)
      node.remainingTime = std::max(node.remainingTime, nodes[succ].remainingTime);
    node.remainingTime += node.duration;
    if (breakdown) {
      addScaled(result.busyTime, busy);
      result.timeByExactness[node.exactness] += node.duration;
    }
  }
  result.runtime = listSchedule(model, nodes);
  return result;
}

}

FailureOr<RuntimeEstimate> mlir::epic::estimateRuntime(
    const ExecutionGraph &graph, const CsdModel &model, bool breakdown) {
  if (graph.guards.empty())
    return scheduleGraph(graph, model, {}, breakdown);
  SmallVector<GuardSide> sides(graph.guards.size(), 0);
  llvm::SmallSetVector<unsigned, 4> weighted;
  llvm::SmallSetVector<std::pair<unsigned, std::optional<RegionIdx>>, 4> choices;
  for (const auto &region : graph.regions) {
    if (!region.guardBranch || !region.hasEvents || !region.isReached())
      continue;
    unsigned index = region.guardBranch->guard;
    const Guard &guard = graph.guards[index];
    if (!guard.needsChoice())
      continue;
    if (guard.thenFraction)
      weighted.insert(index);
    else
      choices.insert({index, region.parent});
  }
  constexpr unsigned kMaxProbabilityGuards = 16;
  if (weighted.size() > kMaxProbabilityGuards)
    return emitOutcome(graph.program, Outcome::intractable)
           << "estimates the cost of " << weighted.size()
           << " weighted conditionals that contain an event, over the cap of " << kMaxProbabilityGuards
           << ": each is enumerated on both branches, 2^" << weighted.size() << " schedules";
  auto expected = [&](MutableArrayRef<GuardSide> sides) {
    if (weighted.empty())
      return scheduleGraph(graph, model, sides, breakdown);
    RuntimeEstimate estimate;
    for (uint64_t bits = 0; bits < (uint64_t(1) << weighted.size()); ++bits) {
      double probability = 1.0;
      for (auto [bit, guard] : llvm::enumerate(weighted)) {
        sides[guard] = (bits >> bit) & 1;
        probability *= *graph.guards[guard].fractionOf(sides[guard]);
      }
      if (!probability)
        continue;
      const auto path = scheduleGraph(graph, model, sides, breakdown);
      estimate.runtime += probability * path.runtime;
      if (breakdown) {
        addScaled(estimate.busyTime, path.busyTime, probability);
        for (auto [total, time] : llvm::zip_equal(estimate.timeByExactness, path.timeByExactness))
          total += probability * time;
      }
    }
    return estimate;
  };

  if (choices.empty())
    return expected(sides);

  // Resolve inner choices first, forcing the enclosing path during each comparison.
  RuntimeEstimate worst;
  for (auto [guard, parent] : llvm::reverse(choices)) {
    auto path = sides;
    for (; parent; parent = graph.regions[*parent].parent) {
      auto branch = graph.regions[*parent].guardBranch;
      if (branch && !graph.guards[branch->guard].thenFraction)
        path[branch->guard] = branch->side;
    }
    path[guard] = 0;
    auto left = expected(path);
    path[guard] = 1;
    auto right = expected(path);
    sides[guard] = right.runtime > left.runtime;
    const auto &longer = sides[guard] ? right : left;
    if (longer.runtime > worst.runtime)
      worst = longer;
  }
  return worst;
}

FailureOr<ExecutionCost> mlir::epic::estimateCost(ProgramOp program, const CsdModel &model) {
  ExecutionGraph graph = extractExecutionGraph(program, model);
  auto estimate = estimateRuntime(graph, model);
  if (failed(estimate))
    return failure();
  ExecutionCost result;
  result.runtimeNs = toNanoseconds(estimate->runtime);
  result.numUnknownRegions = graph.unknownRegions.size();
  result.numUnsizedEvents = graph.unsizedEvents.size();
  for (RegionIdx region : graph.unknownRegions)
    result.uncosted.insert(graph.regions[region].op->getLoc());
  for (EventIdx event : graph.unsizedEvents)
    result.uncosted.insert(graph.events[event].op->getLoc());
  return result;
}

void ExecutionCost::writeTo(ModuleOp module) const {
  Builder builder(module.getContext());
  bool degraded = !uncosted.empty();
  module->setAttr(annot::kRuntimeEstimate,
                  builder.getDictionaryAttr(
                      {builder.getNamedAttr("makespan_ns", builder.getI64IntegerAttr(runtimeNs)),
                       builder.getNamedAttr("degraded", builder.getBoolAttr(degraded))}));
  if (degraded) {
    StringRef profilePath = llvm::sys::path::filename(lookupProfile(module.getContext()).path);
    mlir::emitWarning(module.getLoc(), "the reported estimate is a lower bound: ")
        << numUnknownRegions
        << " region(s) of the lowered program have no multiplicity that the IR "
           "or profile '"
        << profilePath << "' states, and are costed once; " << numUnsizedEvents
        << " event(s) have no size and are costed at zero";
  }
}
