// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "PlacementSpace.h"

#include "Analysis/CandidateDiagnostics.h"
#include "Analysis/ComputeOps.h"
#include "Analysis/DefUse.h"
#include "Analysis/TilingAnalysis.h"
#include "Analysis/WorkflowGraph.h"

#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"

using namespace mlir;
using namespace mlir::epic;

static void intersectUnits(SmallVectorImpl<ComputeUnit> &units, ArrayRef<ComputeUnit> allowed) {
  llvm::erase_if(units, [&](ComputeUnit unit) { return !llvm::is_contained(allowed, unit); });
}

static bool isLayoutOp(Operation *op) {
  return isa<linalg::TransposeOp, linalg::BroadcastOp, linalg::CopyOp>(op);
}

static bool needsPlacement(const PlacementNode &node) {
  return !node.canFollow || isComputeOp(node.op) || isa<StreamOp>(node.op) || canTileAcrossWorkers(node.op);
}

static const PlacementNode *preferredBodyMember(ArrayRef<PlacementNode> members, bool independent) {
  auto rank = [independent](const PlacementNode &member) {
    return std::pair(independent && member.units.size() == 1, member.units.size());
  };
  const PlacementNode *lead = nullptr;
  for (const PlacementNode &member : members) {
    if (!needsPlacement(member))
      continue;
    if (!lead || rank(member) > rank(*lead))
      lead = &member;
  }
  return lead;
}

static LogicalResult constrainBody(PlacementNode &root, const CsdModel &model,
                                   ArrayRef<PlacementNode> members, bool separateBranches) {
  ComputeUnitList &units = root.units;
  bool independent = separateBranches && root.allows(model.controlUnit());
  const PlacementNode *preferred = preferredBodyMember(members, independent);
  root.canFollow = !preferred;
  if (independent && preferred) {
    root.branchControlUnits = std::move(units);
    units = model.enabledUnits();
  }
  for (const PlacementNode &member : members)
    if (!root.placesIndependently(member))
      intersectUnits(units, member.units);
  if (preferred)
    llvm::stable_sort(units, [&](ComputeUnit a, ComputeUnit b) {
      return llvm::find(preferred->units, a) < llvm::find(preferred->units, b);
    });
  if (!units.empty())
    return success();

  InFlightDiagnostic diag =
      emitOutcome(root.op, Outcome::infeasible)
      << "has no unit its region body can run on: CSD model '" << model.getName()
      << "' has none that can execute every operation inside it, and a body "
         "takes the enclosing op's placement rather than one of its own";
  for (const PlacementNode &member : members) {
    if (root.placesIndependently(member) || member.units.size() == model.enabledUnits().size())
      continue;
    Diagnostic &note = diag.attachNote(member.op->getLoc())
                       << "'" << member.op->getName() << "' may run only on ";
    llvm::interleaveComma(member.units, note, [&](ComputeUnit unit) { note << model.unitName(unit); });
  }
  return failure();
}

static Operation *computationOutsideEveryStream(Operation *root) {
  // Each branch member has already been checked in its own placement scope.
  if (hasSeparateBranches(root) || !isTaskLevel(root))
    return nullptr;
  Operation *found = nullptr;
  root->walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (isa<StreamOp>(op) || canTileAcrossWorkers(op))
      return WalkResult::skip();
    if (!isComputeOp(op))
      return WalkResult::advance();
    found = op;
    return WalkResult::interrupt();
  });
  return found;
}

static LogicalResult filterUnits(Operation *op, const CsdModel &model, ComputeUnitList &units) {
  if (units.empty()) {
    InFlightDiagnostic diag = emitOutcome(op, Outcome::infeasible)
                               << "has no eligible unit in CSD model '" << model.getName() << "'";
    explainUnitRejections(op, model, diag);
    return diag;
  }

  if (Operation *computation = computationOutsideEveryStream(op)) {
    llvm::erase_if(units, [&](ComputeUnit unit) { return model.kernelComputesInLocalMem(unit); });
    if (units.empty()) {
      InFlightDiagnostic diag =
          emitOutcome(op, Outcome::infeasible)
          << "has no unit it may run on: every unit it may take computes "
             "in a memory of its own, where every computation is a stream's, "
             "and '"
          << computation->getName() << "' has no axis a stream splits";
      if (computation != op)
        diag.attachNote(computation->getLoc()) << "the operation with no axis";
      return diag;
    }
  }

  return success();
}

static FailureOr<PlacementNode> candidatesFor(Operation *op, const UnitEligibility &analysis,
                                              SmallVectorImpl<PlacementNode> *branches = nullptr) {
  const CsdModel &model = analysis.model;
  PlacementNode found{op, analysis[op]};
  ComputeUnitList &units = found.units;
  if (hasIndependentlyScheduledRegions(op)) {
    SmallVector<PlacementNode, 0> nested;
    auto &members = branches ? *branches : nested;
    for (Region &region : op->getRegions())
      for (Block &block : region)
        for (Operation &inner : block) {
          if (!isGraphNode(&inner))
            continue;
          auto choices = candidatesFor(&inner, analysis);
          if (failed(choices))
            return failure();
          members.push_back(std::move(*choices));
        }
    if (failed(constrainBody(found, model, members, branches != nullptr)))
      return failure();
  } else if (!isComputeOp(op) || isLayoutOp(op)) {
    found.canFollow = true;
  } else if (!isa<CallExternalOp>(op)) {
    auto rate = isDenseOp(op) ? &CsdModel::denseThroughput : &CsdModel::vectorThroughput;
    auto total = [&](ComputeUnit unit) { return (model.*rate)(unit) * double(model.numCores(unit)); };
    llvm::stable_sort(units, [&](ComputeUnit a, ComputeUnit b) { return total(a) > total(b); });
  }
  if (isa<cf::AssertOp>(op))
    llvm::erase_if(units, [&](ComputeUnit unit) { return unit != model.controlUnit(); });
  else if (found.canFollow) {
    auto rank = [&](ComputeUnit unit) { return unit == model.controlUnit() ? model.numUnits() : unit.index(); };
    llvm::sort(units, [&](ComputeUnit a, ComputeUnit b) { return rank(a) > rank(b); });
  }
  if (failed(filterUnits(op, model, units)))
    return failure();
  return found;
}

static bool isFlashStreamCandidate(Operation *op) {
  if (viewSrc(op) && !isa<TieDimsOp>(op))
    return true;
  return isa<linalg::LinalgOp>(op) && !isDenseOp(op) && !isLayoutOp(op);
}

static DenseSet<Operation *> flashStreamOps(func::FuncOp func) {
  DenseSet<Operation *> connected;
  func.walk([&](Operation *op) {
    if (connected.contains(op) || !isFlashStreamCandidate(op) ||
        !llvm::any_of(op->getOperands(), inFlash))
      return;
    auto sameStream = [&](Operation *other) {
      return other->getBlock() == op->getBlock() && isFlashStreamCandidate(other);
    };
    BackwardSliceOptions backward(sameStream);
    backward.omitBlockArguments = true;
    auto slice = getSlice(op, backward, ForwardSliceOptions(sameStream));
    connected.insert(slice.begin(), slice.end());
  });
  return connected;
}

static void attachFollowers(SmallVectorImpl<PlacementNode> &nodes) {
  DenseSet<Operation *> colocated;
  auto connect = [&](PlacementNode &node, PlacementNode &neighbour) {
    if (node.canFollow && !neighbour.canFollow &&
        llvm::all_of(neighbour.units, [&](ComputeUnit unit) { return node.allows(unit); }) &&
        colocated.insert(node.op).second)
      neighbour.followers.push_back(node.op);
  };
  // In SSA order each producer is connected before any of the node's consumers.
  DenseMap<Operation *, PlacementNode *> producers;
  for (PlacementNode &node : nodes) {
    visitOperandsDefinedAbove(node.op, [&](OpOperand *use) {
      Operation *source = viewRoot(skipMarkers(use->get())).getDefiningOp();
      PlacementNode *input = producers.lookup(source);
      if (!input)
        return;
      connect(node, *input);
      connect(*input, node);
    });
    producers[node.op] = &node;
  }
  llvm::erase_if(nodes, [&](const PlacementNode &node) { return colocated.contains(node.op); });
}

FailureOr<PlacementSpace> mlir::epic::buildPlacementSpace(const UnitEligibility &analysis) {
  func::FuncOp func = analysis.func;
  func.walk(clearPlacement);
  PlacementSpace space{analysis.model};
  SmallVector<PlacementNode, 0> children;
  for (Operation &op : func.front()) {
    if (!isGraphNode(&op))
      continue;
    SmallVector<PlacementNode, 0> branches;
    auto found = candidatesFor(&op, analysis, hasSeparateBranches(&op) ? &branches : nullptr);
    if (failed(found))
      return failure();
    if (!needsPlacement(*found))
      continue;
    for (PlacementNode &member : branches) {
      Operation *inner = member.op;
      if (found->placesIndependently(member)) {
        if (member.units.size() == 1)
          setPlacement(inner, member.units.front());
        else {
          found->branchChoices.push_back(children.size());
          children.push_back(std::move(member));
        }
      } else if (needsPlacement(member)) {
        found->followers.push_back(inner);
      }
    }
    space.nodes.push_back(std::move(*found));
  }

  attachFollowers(space.nodes);
  space.numRoots = space.nodes.size();
  for (PlacementNode &root : space.nodes)
    for (unsigned &member : root.branchChoices)
      member += space.numRoots;
  llvm::move(children, std::back_inserter(space.nodes));

  auto reader = analysis.model.kernelFlashReader();
  if (reader)
    space.flashOps = flashStreamOps(func);
  space.seed.resize(space.nodes.size(), analysis.model.controlUnit());
  auto seed = [&](unsigned pos, ComputeUnit preferred) {
    const auto &node = space.nodes[pos];
    if (reader && node.allows(*reader) && space.flashOps.contains(node.op))
      preferred = *reader;
    space.seed[pos] = node.allows(preferred) ? preferred : node.units.front();
  };
  for (auto [pos, root] : llvm::enumerate(space.roots())) {
    seed(pos, root.units.front());
    for (unsigned member : root.branchChoices)
      seed(member, space.seed[pos]);
  }
  space.write(space.seed);
  for (auto [pos, node] : llvm::enumerate(space.nodes)) {
    auto index = [&](Operation *op) {
      if (auto number = lastNodeNumber(op))
        space.indices[*number] = pos;
    };
    index(node.op);
    llvm::for_each(node.followers, index);
  }
  return space;
}

void PlacementSpace::write(ArrayRef<ComputeUnit> placements, const IRMapping &opMap) const {
  for (auto [idx, node] : llvm::enumerate(nodes)) {
    Operation *op = opMap.lookupOrDefault(node.op);
    ComputeUnit body = placements[idx], unit = body;
    if (!node.branchControlUnits.empty()) {
      if (llvm::is_contained(node.branchControlUnits, body)) {
        op->removeAttr(annot::kBodyPlacement);
      } else {
        unit = model.controlUnit();
        op->setAttr(annot::kBodyPlacement, StringAttr::get(op->getContext(), model.unitName(body)));
      }
    }
    setPlacement(op, unit);
    for (Operation *follower : node.followers)
      setPlacement(opMap.lookupOrDefault(follower), body);
  }
}
