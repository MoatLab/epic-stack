// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "CostModel.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVectorExtras.h"

#include <algorithm>
#include <vector>

using namespace mlir;
using namespace mlir::epic;
using namespace mlir::epic::cost;

namespace {

class BusyIntervals {
public:
  EstimatedSeconds earliestFit(EstimatedSeconds from, EstimatedSeconds duration) const {
    EstimatedSeconds start = from;
    for (const auto &[begin, end] : intervals) {
      if (begin >= start + duration)
        break;
      if (end > start)
        start = end;
    }
    return start;
  }

  void reserve(EstimatedSeconds begin, EstimatedSeconds duration) {
    std::pair<EstimatedSeconds, EstimatedSeconds> busy{begin, begin + duration};
    intervals.insert(llvm::upper_bound(intervals, busy, llvm::less_first()), busy);
  }

private:
  std::vector<std::pair<EstimatedSeconds, EstimatedSeconds>> intervals;
};

struct ResourceSchedule {
  explicit ResourceSchedule(const CsdModel &model)
      : dies(model.flash().channels, SmallVector<BusyIntervals, 8>(model.flash().diesPerChannel)),
        bus(model.flash().channels) {
    for (ComputeUnit unit : model.units())
      compute.emplace_back(model.numCores(unit));
  }
  SmallVector<SmallVector<BusyIntervals, 8>, 0> dies, compute;
  SmallVector<BusyIntervals, 0> bus;
  BusyIntervals link, slm;
};

struct Reservation {
  MutableArrayRef<BusyIntervals> pool;
  int64_t required;
  EstimatedSeconds duration, offset;

  EstimatedSeconds earliestFit(EstimatedSeconds from) const {
    if (pool.size() == 1)
      return pool.front().earliestFit(from, duration);
    auto times = llvm::map_to_vector<8>(pool, [&](const BusyIntervals &busy) {
      return busy.earliestFit(from, duration);
    });
    auto nth = times.begin() + (required - 1);
    std::nth_element(times.begin(), nth, times.end());
    return *nth;
  }

  void reserve(EstimatedSeconds start) const {
    int64_t remaining = required;
    for (BusyIntervals &busy : pool)
      if (busy.earliestFit(start, duration) <= start) {
        busy.reserve(start, duration);
        if (!--remaining)
          return;
      }
  }
};
using Reservations = SmallVector<Reservation, 4>;

EstimatedSeconds earliestStart(EstimatedSeconds from, ArrayRef<Reservation> reservations) {
  EstimatedSeconds start = from;
  for (bool moved = true; moved;) {
    moved = false;
    for (const Reservation &reservation : reservations) {
      EstimatedSeconds at = start + reservation.offset;
      EstimatedSeconds fit = reservation.earliestFit(at);
      if (fit > at && fit - reservation.offset > start) {
        start = fit - reservation.offset;
        moved = true;
      }
    }
  }
  return start;
}

Reservations reserveNode(ResourceSchedule &resources, const ScheduleNode &node) {
  Reservations reservations;
  llvm::SmallDenseMap<BusyIntervals *, unsigned, 4> byPool;
  auto add = [&](Reservation r) {
    auto [it, added] = byPool.try_emplace(r.pool.data(), reservations.size());
    if (added) {
      reservations.push_back(r);
      return;
    }
    Reservation &held = reservations[it->second];
    held.required = std::max(held.required, r.required);
    held.duration += r.duration;
    held.offset = std::min(held.offset, r.offset);
  };

  auto channel = [&](unsigned k, const PartCost &part) {
    return std::array<Reservation, 2>{
        {{resources.dies[k], part.busyDiesPerChannel, part.times.sense, part.start},
         {resources.bus[k], 1, part.times.dataOut, part.dataAt}}};
  };
  const PartCost *paired = nullptr;
  for (const PartCost &partCost : node.parts) {
    const PhaseTimes &p = partCost.times;
    if (p.link > 0)
      add({resources.link, 1, p.link, partCost.dataAt});
    if (p.slm > 0)
      add({resources.slm, 1, p.slm, partCost.dataAt});
    if (!p.flash)
      continue;
    bool direct = partCost.readsDedicatedChannel();
    if (direct && !node.pipelineIters) {
      paired = &partCost;
      continue;
    }
    unsigned count = direct ? partCost.numWorkers : resources.bus.size();
    for (unsigned k = 0; k < count; ++k)
      for (Reservation r : channel(k, partCost))
        add(r);
  }
  for (const auto &use : node.cores) {
    if (!node.isKernel && !use.compute && !paired)
      continue;
    auto &cores = resources.compute[use.unit.index()];
    auto onCore = [&](unsigned k) {
      Reservations option;
      if (node.isKernel)
        option.push_back({cores[k], 1, node.duration, 0});
      else if (use.compute > 0)
        option.push_back({cores[k], 1, use.compute, use.offset});
      if (paired)
        llvm::append_range(option, channel(k, *paired));
      return option;
    };
    if (use.pinned || use.workers >= cores.size()) {
      for (unsigned k = 0; k < std::min<size_t>(use.workers, cores.size()); ++k)
        reservations.append(onCore(k));
      continue;
    }
    SmallVector<std::pair<EstimatedSeconds, unsigned>, 8> starts;
    for (unsigned k = 0; k < cores.size(); ++k)
      starts.emplace_back(earliestStart(node.earliest, onCore(k)), k);
    std::partial_sort(starts.begin(), starts.begin() + use.workers, starts.end());
    for (unsigned k : llvm::make_second_range(ArrayRef(starts).take_front(use.workers)))
      reservations.append(onCore(k));
  }
  return reservations;
}

}

EstimatedSeconds mlir::epic::cost::listSchedule(const CsdModel &model, MutableArrayRef<ScheduleNode> nodes) {
  EstimatedSeconds runtime = 0;
  if (nodes.empty())
    return runtime;
  ResourceSchedule resources(model);
  SmallVector<unsigned> ready;
  for (auto [idx, node] : llvm::enumerate(nodes))
    if (!node.pendingPreds)
      ready.push_back(idx);
  while (!ready.empty()) {
    auto pick = llvm::max_element(ready, [&](unsigned a, unsigned b) {
      return nodes[a].remainingTime < nodes[b].remainingTime;
    });
    const ScheduleNode &node = nodes[*pick];
    ready.erase(pick);
    Reservations reservations = reserveNode(resources, node);
    EstimatedSeconds start = earliestStart(node.earliest, reservations);
    EstimatedSeconds finish = start + node.duration;
    for (const Reservation &reservation : reservations)
      reservation.reserve(start + reservation.offset);

    runtime = std::max(runtime, finish);

    for (unsigned succ : node.succs) {
      nodes[succ].earliest = std::max(nodes[succ].earliest, finish);
      if (--nodes[succ].pendingPreds == 0)
        ready.push_back(succ);
    }
  }
  return runtime;
}
