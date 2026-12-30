// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "StreamBuilder.h"
#include "StreamScheduler.h"

#include "Analysis/ComputeOps.h"
#include "Analysis/DefUse.h"
#include "Analysis/LoopDependence.h"
#include "Analysis/SizeAnalysis.h"
#include "Analysis/StreamMemory.h"
#include "Analysis/TilingAnalysis.h"
#include "Analysis/WorkflowGraph.h"

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Dominance.h"
#include "llvm/ADT/STLExtras.h"

using namespace mlir;
using namespace mlir::epic;

namespace {

bool contiguousSlice(Value value, unsigned dim, SizeResolver &sizes) {
  return inSlm(value) || llvm::all_of(llvm::seq(dim), [&](unsigned outer) {
    auto size = sizes.of(value, outer);
    return size && size->value == 1;
  });
}

using TilingRank = std::tuple<bool, int64_t, bool, int64_t>;

std::optional<TilingRank> rankTiling(linalg::LinalgOp op, TilingOption &option, int64_t extent, bool local,
                                     bool direct, SizeResolver &sizes) {
  bool reachesFlash = false;
  int64_t bytes = 0;
  std::pair<bool, int64_t> bestInput{false, -1};
  for (OpOperand &operand : op->getOpOperands()) {
    auto dim = option.operandDims[operand.getOperandNumber()];
    if (!dim)
      continue;
    Value value = operand.get();
    if (!contiguousSlice(value, *dim, sizes))
      return std::nullopt;
    bool flash = inFlash(value);
    reachesFlash |= flash;
    auto size = sizes.bytes(value);
    if (!size)
      return std::nullopt;
    if (local || flash)
      bytes += size->value;
    if (op.isDpsInit(&operand)) {
      if (!contiguousSlice(op.getTiedOpResult(&operand), *dim, sizes))
        return std::nullopt;
    } else {
      bool preferred = direct && flash;
      std::pair<bool, int64_t> score{preferred, preferred ? 0 : size->value};
      if (score > bestInput) {
        option.srcOperand = operand.getOperandNumber();
        bestInput = score;
      }
    }
  }
  return TilingRank{!reachesFlash, -bytes, option.kind != TilingOption::Parallel, -extent};
}

int64_t workerCount(std::optional<ComputeUnit> placement, int64_t extent, const CsdModel &model) {
  int64_t cores = placement ? model.numCores(*placement) : 1;
  return ShapedType::isDynamic(extent) ? cores : std::min(cores, extent);
}

bool exceedsWorkerShare(linalg::LinalgOp op, ComputeUnit unit, int64_t numWorkers,
                        const CsdModel &model, SizeResolver &sizes) {
  Bytes share = workerBudget(op, unit, numWorkers, model, sizes);
  auto exceeds = [&](Value value) {
    if (!isa<ShapedType>(value.getType()) || unitHolding(getValueLocation(value), model))
      return false;
    auto bytes = sizes.bytes(value);
    return bytes && bytes->value > share;
  };
  return llvm::any_of(op->getOperands(), exceeds) || llvm::any_of(op->getResults(), exceeds);
}

struct GroupMember {
  SmallVector<TilingOption> options;
  bool fusionOnly = false;
  unsigned group = 0;
};

using Members = llvm::MapVector<Operation *, GroupMember>;

std::optional<GroupMember> groupMember(Operation *op, const CsdModel &model, int64_t outerWorkers,
                                       SizeResolver &sizes) {
  auto options = getTilingOptions(op);
  if (options.empty())
    return std::nullopt;
  auto placement = placementOf(op);
  bool local = model.kernelComputesInLocalMem(placement);
  if (isa<CompactOp>(op))
    return GroupMember{std::move(options), !local};
  bool required = local && canTileAcrossWorkers(options);
  auto needsStream = [&](int64_t extent) {
    return required || workerCount(placement, extent, model) > 1;
  };
  if (auto gather = dyn_cast<GatherOp>(op)) {
    int64_t rows = gather.getIndices().getType().getDimSize(0);
    if (rows == 1 || !needsStream(rows))
      return std::nullopt;
    return GroupMember{std::move(options)};
  }

  auto linalgOp = cast<linalg::LinalgOp>(op);
  SmallVector<int64_t> extents;
  for (unsigned dim : llvm::seq(linalgOp.getNumLoops())) {
    auto size = sizes.itersOf(linalgOp, dim);
    if (!size || !size->value)
      return std::nullopt;
    extents.push_back(size->value);
  }

  bool singleton = llvm::all_of(extents, [](int64_t n) { return n == 1; });
  bool direct = model.flashPath(placement).isDirect();
  SmallVector<std::optional<TilingRank>> ranks(extents.size());
  for (TilingOption &option : options) {
    int64_t extent = extents[option.iterDim];
    if (extent != 1 || singleton)
      ranks[option.iterDim] = rankTiling(linalgOp, option, extent, local, direct, sizes);
  }
  llvm::erase_if(options, [&](const TilingOption &option) { return !ranks[option.iterDim]; });
  if (options.empty())
    return std::nullopt;
  llvm::stable_sort(options, [&](const TilingOption &a, const TilingOption &b) {
    return ranks[a.iterDim] < ranks[b.iterDim];
  });
  const TilingOption &chosen = options.front();
  int64_t extent = chosen.kind == TilingOption::Ordered ? 1 : extents[chosen.iterDim];
  if (needsStream(extent) || (placement && exceedsWorkerShare(linalgOp, *placement, outerWorkers, model, sizes)))
    return GroupMember{std::move(options)};
  if (fillValueOf(op))
    return GroupMember{std::move(options), true};
  return std::nullopt;
}

bool acceptLoopFusion(StreamScheduler &scheduler, Operation *producer, Operation *consumer) {
  auto from = lastNodeNumber(producer), into = lastNodeNumber(consumer);
  if (!from || !into)
    return true;
  NodePair pair{*from, *into};
  if (llvm::is_contained(scheduler.overrides.rejectedLoopFusions, pair))
    return false;
  scheduler.plan.loopFusionPairs.push_back(pair);
  return true;
}

bool chooseTiling(StreamGroup &group, const Members &members, const StreamGroup &producer) {
  DominanceInfo dominance;
  auto inside = [&](Operation *op) { return group.contains(op); };
  SmallPtrSet<Operation *, 4> mustSplit;
  for (Operation *op : group.keys()) {
    if (producer.contains(op))
      mustSplit.insert(op);
    for (Operation *user : op->getUsers()) {
      if (inside(user))
        mustSplit.insert(op);
      else if (!dominance.properlyDominates(group.back().first, user, false))
        return false;
    }
    for (Value init : cast<DestinationStyleOpInterface>(op).getDpsInits())
      if (inside(init.getDefiningOp()) && !llvm::all_of(init.getUsers(), inside))
        return false;
  }

  auto compatible = [&](Operation *member, const TilingOption &option) {
    auto op = cast<DestinationStyleOpInterface>(member);
    for (OpOperand &operand : op->getOpOperands()) {
      auto dim = option.operandDims[operand.getOperandNumber()];
      if (!dim && mustSplit.contains(member) && op.isDpsInit(&operand))
        return false;
      auto result = dyn_cast<OpResult>(operand.get());
      if (!result)
        continue;
      auto earlier = group.find(result.getOwner());
      if (earlier == group.end())
        continue;
      auto writer = cast<DestinationStyleOpInterface>(result.getOwner());
      unsigned init = writer.getTiedOpOperand(result)->getOperandNumber();
      if (!dim || earlier->second.operandDims[init] != dim)
        return false;
    }
    return true;
  };

  auto extend = [&](auto &&self, auto it) -> bool {
    if (it == group.end())
      return true;
    auto &[op, selected] = *it;
    for (const TilingOption &option : members.at(op).options) {
      if (!compatible(op, option))
        continue;
      selected = option;
      if (self(self, std::next(it)))
        return true;
    }
    return false;
  };
  return extend(extend, group.begin());
}

SmallVector<StreamGroup, 0> fuseGroups(Members &members, StreamScheduler &scheduler) {
  SmallVector<StreamGroup, 0> groups(members.size());
  for (auto [index, entry] : llvm::enumerate(members)) {
    auto &[op, member] = entry;
    groups[index].try_emplace(op, member.options.front());
    member.group = index;
  }
  for (const auto &[consumer, member] : members) {
    StreamGroup &into = groups[member.group];
    const TilingOption &preferred = member.options.front();
    SmallPtrSet<Operation *, 4> visited;
    for (auto [number, dim] : llvm::enumerate(preferred.operandDims)) {
      if (!dim)
        continue;
      Operation *producer = consumer->getOperand(number).getDefiningOp();
      if (!producer || producer->getBlock() != consumer->getBlock())
        continue;
      auto it = members.find(producer);
      if (it == members.end() || it->second.group == member.group ||
          (it->second.fusionOnly && number == preferred.srcOperand) ||
          !visited.insert(producer).second || placementOf(producer) != placementOf(consumer))
        continue;
      StreamGroup &from = groups[it->second.group];
      StreamGroup fused;
      SmallVector<Operation *> ops(from.keys());
      llvm::append_range(ops, into.keys());
      llvm::sort(ops, [](Operation *a, Operation *b) { return a != b && a->isBeforeInBlock(b); });
      for (Operation *op : ops)
        fused.try_emplace(op);
      if (!chooseTiling(fused, members, from) || !acceptLoopFusion(scheduler, producer, consumer))
        continue;
      for (Operation *op : from.keys())
        members.at(op).group = member.group;
      from.clear();
      into = std::move(fused);
    }
  }
  llvm::erase_if(groups, [&](const StreamGroup &group) {
    return group.empty() || (group.size() == 1 && members.at(group.front().first).fusionOnly);
  });
  return groups;
}

}

void StreamScheduler::groupStreams() {
  eraseDeadOps(func);
  Members members;
  SizeResolver sizes(lookupProfile(func.getContext()), TileBound::whole);
  SmallVector<std::pair<scf::ForOp, ScatterSplit>> scatterSplits;
  for (Operation &root : func.getBody().getOps()) {
    int64_t outerWorkers = 1;
    auto collect = [&](Operation *op) {
      if (auto member = groupMember(op, model, outerWorkers, sizes))
        members.try_emplace(op, std::move(*member));
    };
    root.walk<WalkOrder::PreOrder>([&](Operation *op) {
      if (auto stream = dyn_cast<StreamOp>(op)) {
        // Packing a nested stream's output can require a separate scan.
        stream.walk([&](CompactOp compact) { collect(compact); });
        return WalkResult::skip();
      }
      if (auto loop = dyn_cast<scf::ForOp>(op)) {
        auto split = scatterSplitOf(loop);
        if (!split)
          return WalkResult::advance();
        auto size = sizes.bytes(loop.getInitArgs()[split->writes.front().pos]);
        if (!size || !size->value)
          return WalkResult::advance();
        auto count = loop.getStaticTripCount();
        int64_t extent = count ? count->getSExtValue() : ShapedType::kDynamic;
        auto placement = placementOf(op);
        int64_t workers = workerCount(placement, extent, model);
        if (op == &root)
          outerWorkers = std::max<int64_t>(1, workers);
        if (workers > 1 || model.kernelComputesInLocalMem(placement))
          scatterSplits.emplace_back(loop, std::move(*split));
        return WalkResult::advance();
      }
      if (hasIndependentlyScheduledRegions(op))
        return WalkResult::advance();
      collect(op);
      return WalkResult::skip();
    });
  }
  auto groups = fuseGroups(members, *this);
  for (auto &[loop, split] : scatterSplits)
    createScatterStream(loop, split);
  createGroupStreams(groups);
  eraseDeadOps(func);
}
