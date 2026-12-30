// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "PlanSpace.h"

#include "Analysis/CandidateDiagnostics.h"
#include "Analysis/WorkflowGraph.h"
#include "llvm/Support/ErrorHandling.h"

using namespace mlir;
using namespace mlir::epic;
using namespace mlir::epic::search;

LogicalResult PlanSpace::addSnapshot(OwningOpRef<ModuleOp> module, SmallVector<FusionEdge> edges) {
  UnitEligibility analysis(llvm::getSingleElement(module->getOps<func::FuncOp>()), model);
  auto space = buildPlacementSpace(analysis);
  if (failed(space))
    return failure();
  snapshots.push_back({std::move(module), std::move(edges), std::move(*space)});
  collectFusionSites(analysis, snapshots.back().sites);
  return success();
}

// Generated alternatives can be rejected without rejecting the input workflow.
LogicalResult PlanSpace::trySnapshot(OwningOpRef<ModuleOp> module, SmallVector<FusionEdge> edges) {
  MLIRContext *ctx = module->getContext();
  SmallVector<Diagnostic> errors;
  {
    DiagnosticCapture scope(ctx);
    LogicalResult result = addSnapshot(std::move(module), std::move(edges));
    if (succeeded(result) || scope.outcome() != Outcome::fault)
      return result;
    errors = std::move(scope.captured);
  }
  emitCapturedDiagnostics(ctx, errors);
  llvm::reportFatalInternalError("epic-search-candidates: a snapshot failed without a rejection");
}

FailureOr<PlanSpace> PlanSpace::build(OwningOpRef<ModuleOp> module, const CsdModel &model, bool joint) {
  PlanSpace space(model, joint);
  Builder builder(module->getContext());
  int64_t nextNodeNumber = 0;
  module->walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (isGraphNode(op))
      op->setAttr(annot::kNode, builder.getDenseI64ArrayAttr({nextNodeNumber++}));
  });
  space.snapshotOf[{}] = 0;
  if (failed(space.addSnapshot(std::move(module), {})))
    return failure();
  return space;
}

std::optional<unsigned> PlanSpace::nextFusedSnapshot(unsigned snapshotIndex, bool seedOnly) {
  Snapshot &snapshot = snapshots[snapshotIndex];
  const FusionSites &sites = snapshot.sites;
  auto firstValid = [&](auto &&edges) -> std::optional<unsigned> {
    for (const FusionEdge &edge : edges)
      if (auto next = withEdge(snapshotIndex, edge))
        return next;
    return std::nullopt;
  };
  if (seedOnly)
    return firstValid(seedFusionEdges(sites, model, snapshot.placement.flashOps));
  return firstValid(llvm::make_first_range(sites));
}

Candidate PlanSpace::seed() {
  unsigned snapshotIndex = 0;
  while (auto next = nextFusedSnapshot(snapshotIndex, /*seedOnly=*/true))
    snapshotIndex = *next;
  const Snapshot &seed = snapshots[snapshotIndex];
  Candidate from{snapshotIndex, seed.placement.seed};
  if (!joint)
    while (auto next = nextFusedSnapshot(from.snapshotIndex, /*seedOnly=*/false))
      from = migrateTo(from, *next);
  return from;
}

void PlanSpace::Snapshot::applyPlacements(const Candidate &candidate, const IRMapping &mapping) const {
  if (candidate.placements != placement.seed)
    placement.write(candidate.placements, mapping);
}

OwningOpRef<ModuleOp> PlanSpace::placedClone(const Candidate &candidate) const {
  const Snapshot &snapshot = snapshots[candidate.snapshotIndex];
  IRMapping mapping;
  OwningOpRef<ModuleOp> clone(cast<ModuleOp>(snapshot.module.get()->clone(mapping)));
  snapshot.applyPlacements(candidate, mapping);
  return clone;
}

OwningOpRef<ModuleOp> PlanSpace::takePlaced(const Candidate &candidate) {
  Snapshot &snapshot = snapshots[candidate.snapshotIndex];
  snapshot.applyPlacements(candidate);
  return std::move(snapshot.module);
}

void PlanSpace::placementMoves(const Candidate &from, std::vector<Move> &found) {
  const auto &space = snapshots[from.snapshotIndex].placement;
  const auto &placements = from.placements;
  auto reassign = [&](ArrayRef<unsigned> positions, ComputeUnit target, MoveKind kind) {
    if (positions.empty())
      return;
    found.push_back({kind, from});
    for (unsigned pos : positions)
      found.back().target.placements[pos] = target;
  };
  for (unsigned root = 0; root < space.numRoots; ++root) {
    const PlacementNode &node = space.nodes[root];
    for (ComputeUnit unit : node.units) {
      if (unit == placements[root])
        continue;
      SmallVector<unsigned, 4> group{root};
      for (unsigned member : node.branchChoices)
        if (placements[member] == placements[root] && space.nodes[member].allows(unit))
          group.push_back(member);
      reassign(group, unit, MoveKind::node);
    }
    for (unsigned member : node.branchChoices)
      for (ComputeUnit unit : space.nodes[member].units)
        if (unit != placements[member])
          reassign(member, unit, MoveKind::node);
  }
  for (ComputeUnit src : model.enabledUnits())
    for (ComputeUnit target : model.enabledUnits()) {
      if (src == target)
        continue;
      SmallVector<unsigned> group;
      for (auto [pos, node] : llvm::enumerate(space.nodes))
        if (placements[pos] == src && node.allows(target))
          group.push_back(pos);
      reassign(group, target, MoveKind::unit);
    }
}

std::vector<Move> PlanSpace::fusionMoves(const Candidate &from, const std::optional<StreamPlan> &plan,
                                         std::optional<NodePair> adjacent) {
  std::vector<Move> found;
  if (!joint)
    return found;
  auto related = [&](NodePair edge) {
    if (!adjacent)
      return true;
    return edge != *adjacent && llvm::any_of(edge, [&](int64_t node) {
      return llvm::is_contained(*adjacent, node);
    });
  };
  Snapshot &snapshot = snapshots[from.snapshotIndex];
  for (const FusionEdge &edge : llvm::make_first_range(snapshot.sites)) {
    if (!related(edge.first))
      continue;
    if (auto next = withEdge(from.snapshotIndex, edge))
      found.push_back({MoveKind::fusion, migrateTo(from, *next), edge.first});
  }
  // Recompute alternatives precede all unfusions in the search order.
  std::vector<Move> unfusions;
  for (const FusionEdge &edge : snapshot.edges) {
    auto [nodes, recompute] = edge;
    if (!related(nodes))
      continue;
    auto reduced = withoutEdge(from.snapshotIndex, edge);
    if (!reduced)
      continue;
    if (auto next = withEdge(*reduced, {nodes, !recompute}))
      found.push_back({MoveKind::fusion, migrateTo(from, *next), nodes});
    unfusions.push_back({MoveKind::unfusion, migrateTo(from, *reduced), nodes});
  }
  llvm::move(unfusions, std::back_inserter(found));
  if (!plan)
    return found;
  for (NodePair pair : plan->loopFusionPairs) {
    if (!related(pair))
      continue;
    found.push_back({MoveKind::loopFusion, from, pair});
    auto &rejected = found.back().target.streams.rejectedLoopFusions;
    rejected.insert(llvm::upper_bound(rejected, pair), pair);
  }
  return found;
}

std::vector<Move> search::parameterMoves(const Candidate &from, const StreamPlan &plan,
                                         const StreamPlan *before) {
  std::vector<Move> found;
  plan.forEachAdjustment(from.streams, before, [&](StreamField field, StreamOverrides streams) {
    found.push_back({parameterKind(field), {from.snapshotIndex, from.placements, std::move(streams)}});
  });
  return found;
}

std::vector<Move> PlanSpace::moves(const Candidate &from, const std::optional<StreamPlan> &plan) {
  std::vector<Move> found;
  placementMoves(from, found);
  llvm::move(fusionMoves(from, plan), std::back_inserter(found));
  if (plan)
    llvm::move(parameterMoves(from, *plan), std::back_inserter(found));
  return found;
}

std::optional<unsigned> PlanSpace::withEdge(unsigned snapshotIndex, const FusionEdge &edge) {
  Snapshot &from = snapshots[snapshotIndex];
  std::vector<FusionEdge> edgeSet(from.edges.begin(), from.edges.end());
  edgeSet.push_back(edge);
  llvm::sort(edgeSet);
  auto [entry, added] = snapshotOf.try_emplace(std::move(edgeSet));
  if (!added)
    return entry->second;
  OpOperand *site = from.sites.lookup(edge);
  if (!site)
    return std::nullopt;
  bool recompute = edge.second;
  auto fused = fusedClone(*from.module, site, recompute);
  if (!fused)
    return std::nullopt;
  SmallVector<FusionEdge> edges(from.edges);
  edges.push_back(edge);
  if (succeeded(trySnapshot(std::move(fused), std::move(edges))))
    entry->second = snapshots.size() - 1;
  return entry->second;
}

std::optional<unsigned> PlanSpace::withoutEdge(unsigned snapshotIndex, const FusionEdge &edge) {
  std::optional<unsigned> snapshotIdx = 0;
  for (const FusionEdge &preserved : snapshots[snapshotIndex].edges) {
    if (preserved == edge)
      continue;
    snapshotIdx = withEdge(*snapshotIdx, preserved);
    if (!snapshotIdx)
      return std::nullopt;
  }
  return snapshotIdx;
}

Candidate PlanSpace::migrateTo(const Candidate &from, unsigned snapshotIndex) {
  const auto &target = snapshots[snapshotIndex].placement;
  const auto &indices = snapshots[from.snapshotIndex].placement.indices;
  Candidate to{snapshotIndex, target.seed, from.streams};
  for (auto [pos, node] : llvm::enumerate(target.nodes)) {
    auto number = lastNodeNumber(node.op);
    if (auto index = number ? lookupOptional(indices, *number) : std::nullopt) {
      ComputeUnit unit = from.placements[*index];
      if (node.allows(unit))
        to.placements[pos] = unit;
    } else {
      to.placements[pos] = node.units.front();
    }
  }
  return to;
}
