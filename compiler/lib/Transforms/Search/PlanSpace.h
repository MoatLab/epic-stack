// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_LIB_TRANSFORMS_SEARCH_PLANSPACE_H
#define EPIC_LIB_TRANSFORMS_SEARCH_PLANSPACE_H

#include "OperatorFusion.h"
#include "PlacementSpace.h"
#include "Transforms/Streams/StreamScheduler.h"

#include "mlir/IR/OwningOpRef.h"

#include <deque>
#include <map>
#include <optional>
#include <tuple>
#include <vector>

namespace mlir::epic::search {

struct Candidate {
  unsigned snapshotIndex;
  SmallVector<ComputeUnit> placements;
  StreamOverrides streams;

  auto asTuple() const { return std::tie(snapshotIndex, placements, streams.rejectedLoopFusions, streams.values); }
  bool operator<(const Candidate &other) const { return asTuple() < other.asTuple(); }
};

enum class MoveKind : unsigned {
  node,
  unit,
  fusion,
  unfusion,
  loopFusion,
  range,
  chunk,
  workers,
  compositeMove
};

inline MoveKind parameterKind(StreamField field) {
  static constexpr MoveKind kinds[] = {MoveKind::chunk, MoveKind::workers, MoveKind::range};
  static_assert(std::size(kinds) == unsigned(StreamField::numCoveredLoops) + 1);
  return kinds[unsigned(field)];
}

struct Move {
  MoveKind kind;
  Candidate target;
  std::optional<NodePair> edge;
};

std::vector<Move> parameterMoves(const Candidate &from, const StreamPlan &plan,
                                 const StreamPlan *before = nullptr);

class PlanSpace {
public:
  static FailureOr<PlanSpace> build(OwningOpRef<ModuleOp> module, const CsdModel &model, bool joint);
  Candidate seed();

  std::vector<Move> moves(const Candidate &from, const std::optional<StreamPlan> &plan);
  std::vector<Move> fusionMoves(const Candidate &from, const std::optional<StreamPlan> &plan,
                                std::optional<NodePair> adjacent = std::nullopt);

  OwningOpRef<ModuleOp> placedClone(const Candidate &candidate) const;
  OwningOpRef<ModuleOp> takePlaced(const Candidate &candidate);
  unsigned numFusions(const Candidate &candidate) const {
    return snapshots[candidate.snapshotIndex].edges.size();
  }

  const CsdModel &model;

private:
  struct Snapshot {
    OwningOpRef<ModuleOp> module;
    SmallVector<FusionEdge> edges;
    PlacementSpace placement;
    FusionSites sites;

    void applyPlacements(const Candidate &candidate, const IRMapping &mapping = IRMapping()) const;
  };

  PlanSpace(const CsdModel &model, bool joint) : model(model), joint(joint) {}

  LogicalResult addSnapshot(OwningOpRef<ModuleOp> module, SmallVector<FusionEdge> edges);
  LogicalResult trySnapshot(OwningOpRef<ModuleOp> module, SmallVector<FusionEdge> edges);
  std::optional<unsigned> withEdge(unsigned snapshotIndex, const FusionEdge &edge);
  std::optional<unsigned> nextFusedSnapshot(unsigned snapshotIndex, bool seedOnly);
  std::optional<unsigned> withoutEdge(unsigned snapshotIndex, const FusionEdge &edge);
  Candidate migrateTo(const Candidate &from, unsigned snapshotIndex);
  void placementMoves(const Candidate &from, std::vector<Move> &found);

  bool joint;
  std::deque<Snapshot> snapshots;
  std::map<std::vector<FusionEdge>, std::optional<unsigned>> snapshotOf;
};

}

#endif
