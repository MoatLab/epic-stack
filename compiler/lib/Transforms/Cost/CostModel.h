// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_LIB_TRANSFORMS_COST_COSTMODEL_H
#define EPIC_LIB_TRANSFORMS_COST_COSTMODEL_H

#include "Epic/CsdModel.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <optional>
#include <utility>

namespace mlir {
namespace epic {

template <typename T>
void scaleFields(T &cost, double factor) {
  for (auto [name, field] : T::fields)
    cost.*field *= factor;
}

template <typename T>
void addScaled(T &total, const T &cost, double weight = 1.0) {
  for (auto [name, field] : T::fields)
    total.*field += weight * (cost.*field);
}

struct Traffic {
  double flash = 0;
  double slm = 0;
  double local = 0;
  double link = 0;

  static constexpr std::pair<StringLiteral, double Traffic::*> fields[] = {
      {"flash", &Traffic::flash}, {"slm", &Traffic::slm}, {"local", &Traffic::local}, {"link", &Traffic::link}};
};

struct MatrixShape {
  int64_t batch = 1;
  int64_t rows = 1;
  int64_t inner = 1;
  int64_t cols = 1;
  int64_t repeats = 1;
};

struct ComputeWork {
  std::optional<int64_t> flops;
  int64_t denseFlops = 0;
  std::optional<MatrixShape> matrix;
  Bytes loadedBytes = 0;
  int64_t instructions = 0, flashCalls = 0, dmaCalls = 0;

  ComputeWork &operator*=(int64_t factor) {
    if (flops)
      *flops *= factor;
    denseFlops *= factor;
    if (matrix)
      matrix->repeats *= factor;
    loadedBytes *= factor;
    instructions *= factor;
    flashCalls *= factor;
    dmaCalls *= factor;
    return *this;
  }
};

struct FlashDemand {
  bool direct = false;
  double pages = 0;
  int64_t reads = 0;
  int64_t pagesInFlight = 0;
  int64_t prefetchDepth = 0;

  enum class Pattern { strided, fixed, irregular };
  Pattern pattern = Pattern::strided;

  int64_t channelsPerGroup(const Flash &flash) const { return direct ? 1 : flash.channels; }
  int64_t diesPerGroup(const Flash &flash) const { return direct ? flash.diesPerChannel : flash.numDies(); }
};

struct UnitDemand {
  ComputeUnit unit;
  Traffic bytes;
  ComputeWork compute;
  FlashDemand flash;
  EstimatedSeconds fixedTime = 0.0;

  void chargeDma(const LocalMemory &local, int64_t calls, double nonemptyTransfers) {
    compute.dmaCalls += calls;
    fixedTime += nonemptyTransfers * local.dmaOverhead;
  }

  void scale(int64_t count) {
    scaleFields(bytes, count);
    compute *= count;
    flash.pages *= count;
    flash.reads *= count;
    fixedTime *= double(count);
  }

  void mergeRead(const UnitDemand &other, int64_t factor) {
    addScaled(bytes, other.bytes, factor);
    compute.flashCalls += other.compute.flashCalls * factor;
    flash.pages += other.flash.pages * factor;
    flash.reads += other.flash.reads * factor;
    flash.pagesInFlight = std::max(flash.pagesInFlight, other.flash.pagesInFlight);
    flash.prefetchDepth = std::max(flash.prefetchDepth, other.flash.prefetchDepth);
    fixedTime += other.fixedTime * factor;
  }
};

struct PhaseTimes {
  EstimatedSeconds sense = 0.0;
  EstimatedSeconds dataOut = 0.0;
  EstimatedSeconds flash = 0.0;
  EstimatedSeconds link = 0.0;
  EstimatedSeconds slm = 0.0;
  EstimatedSeconds local = 0.0;
  EstimatedSeconds compute = 0.0;
  EstimatedSeconds fixedTime = 0.0;

  static constexpr std::pair<StringLiteral, EstimatedSeconds PhaseTimes::*> fields[] = {
      {"sense", &PhaseTimes::sense}, {"data_out", &PhaseTimes::dataOut},
      {"flash", &PhaseTimes::flash}, {"link", &PhaseTimes::link},
      {"slm", &PhaseTimes::slm}, {"local", &PhaseTimes::local},
      {"compute", &PhaseTimes::compute}, {"fixed", &PhaseTimes::fixedTime}};
};

namespace cost {

struct Multiplicity {
  enum Exactness { exact, bounded, profiled, unknown };
  static constexpr StringLiteral kExactnessNames[] = {"exact", "bounded", "profiled", "unknown"};
  static_assert(std::size(kExactnessNames) == unknown + 1);
  int64_t count = 1;
  Exactness exactness = exact;

  Multiplicity &operator*=(Multiplicity inner) {
    count *= inner.count;
    exactness = std::max(exactness, inner.exactness);
    return *this;
  }
};

using EventIdx = unsigned;

struct PartCost {
  PartCost(EventIdx event, const UnitDemand &demand, int64_t workers, double executions)
      : event(event), demand(demand), numWorkers(workers), executions(executions) {}

  bool readsDedicatedChannel() const { return times.flash > 0 && demand.flash.direct; }

  EventIdx event;
  UnitDemand demand;
  int64_t numWorkers;
  double executions;
  PhaseTimes times;
  int64_t busyDiesPerChannel = 0;
  EstimatedSeconds start = 0, dataAt = 0;
};

struct ScheduleNode {
  struct CoreUse {
    ComputeUnit unit;
    unsigned workers;
    bool pinned = false;
    EstimatedSeconds compute = 0, local = 0, dma = 0, offset = 0;
  };
  SmallVector<PartCost, 1> parts;
  SmallVector<CoreUse, 1> cores;
  EstimatedSeconds duration = 0.0, remainingTime = 0.0, earliest = 0.0;
  bool isKernel = false;
  std::optional<int64_t> pipelineIters;
  Multiplicity::Exactness exactness = Multiplicity::exact;
  unsigned pendingPreds = 0;
  SmallVector<unsigned, 2> succs;
};

EstimatedSeconds listSchedule(const CsdModel &model, MutableArrayRef<ScheduleNode> nodes);

}
}
}

#endif
