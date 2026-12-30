// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_LIB_TRANSFORMS_COST_EXECUTIONGRAPH_H
#define EPIC_LIB_TRANSFORMS_COST_EXECUTIONGRAPH_H

#include "CostModel.h"
#include "Epic/EpicOps.h"

#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <optional>

namespace mlir {
namespace epic {

namespace cost {

using RegionIdx = unsigned;
using GuardSide = unsigned;

struct Guard {
  enum Kind { choice, rate };
  Kind kind;
  std::optional<double> thenFraction;

  bool needsChoice() const { return kind == choice && thenFraction != 0.0 && thenFraction != 1.0; }

  std::optional<double> fractionOf(GuardSide side) const {
    return llvm::transformOptional(thenFraction, [side](double v) { return side == 0 ? v : 1.0 - v; });
  }
};

struct GuardBranch {
  unsigned guard;
  GuardSide side;
};

struct Region {
  enum Kind { task, launch, loop, branch };
  static constexpr StringLiteral kKindNames[] = {"task", "launch", "loop", "branch"};
  static_assert(std::size(kKindNames) == branch + 1);
  Kind kind;
  Operation *op;
  std::optional<RegionIdx> parent;
  Multiplicity local;
  std::optional<GuardBranch> guardBranch;
  Multiplicity total;
  double share = 1.0;
  ComputeUnit unit;
  std::optional<int64_t> numWorkers;
  std::optional<RegionIdx> pipelinedIn;
  bool hasEvents = false;

  bool isReached() const { return total.count > 0 && share > 0; }
};

struct Event {
  enum Kind { flash, sense, transfer, copy, compute, launch, complete };
  static constexpr StringLiteral kKindNames[] = {
      "flash", "sense", "transfer", "copy", "compute", "launch", "complete"};
  static_assert(std::size(kKindNames) == complete + 1);
  Kind kind;
  Operation *op;
  RegionIdx region;
  double bytes = 0;
  UnitDemand demand;
  Multiplicity::Exactness sizeExactness = Multiplicity::exact;
  SmallVector<EventIdx, 2> after;
  bool hasWait = false;
  int64_t lead = 0;

  bool movesBytes() const { return kind == flash || kind == transfer || kind == copy; }
};

struct TaskNode {
  RegionIdx region;
  SmallVector<int64_t, 4> after;
  llvm::iota_range<EventIdx> events;
};

struct ExecutionGraph {
  ProgramOp program;
  SmallVector<TaskNode> tasks;
  SmallVector<int64_t> taskOrder;
  SmallVector<Guard> guards;
  SmallVector<Region> regions;
  SmallVector<Event, 0> events;
  SmallVector<RegionIdx> unknownRegions;
  SmallVector<EventIdx> unsizedEvents;
};

struct RuntimeEstimate {
  EstimatedSeconds runtime = 0.0;
  PhaseTimes busyTime;
  std::array<EstimatedSeconds, Multiplicity::unknown + 1> timeByExactness{};
};

inline int64_t toNanoseconds(EstimatedSeconds seconds) { return std::llround(seconds * 1e9); }

}

FailureOr<cost::RuntimeEstimate> estimateRuntime(const cost::ExecutionGraph &graph, const CsdModel &model,
                                                 bool breakdown = false);

cost::ExecutionGraph extractExecutionGraph(ProgramOp program, const CsdModel &model);
}
}

#endif
