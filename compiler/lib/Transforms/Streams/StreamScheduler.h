// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_LIB_TRANSFORMS_STREAMS_STREAMSCHEDULER_H
#define EPIC_LIB_TRANSFORMS_STREAMS_STREAMSCHEDULER_H

#include "Analysis/WorkflowGraph.h"

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLFunctionalExtras.h"

#include <map>
#include <tuple>

namespace mlir::epic {

enum class StreamField : unsigned { chunk, numWorkers, numCoveredLoops };

struct ParameterKey {
  ParameterKey(StreamField field, StreamOp stream)
      : field(field), nodeNumbers(epic::nodeNumbers(stream)) {}
  ParameterKey(BlockArgument source, ArrayRef<Operation *> readers)
      : field(StreamField::numCoveredLoops),
        nodeNumbers(collectNodeNumbers(source.getContext(), readers).asArrayRef()),
        sourceArg(source.getArgNumber()) {}

  StreamField field;
  ArrayRef<int64_t> nodeNumbers;
  std::optional<unsigned> sourceArg;

  auto asTuple() const { return std::tie(field, nodeNumbers, sourceArg); }
  bool operator<(const ParameterKey &other) const { return asTuple() < other.asTuple(); }
};

struct StreamOverrides {
  SmallVector<NodePair, 0> rejectedLoopFusions;
  std::map<ParameterKey, int64_t> values;

  std::optional<int64_t> get(ParameterKey key) const { return lookupOptional(values, key); }
};

struct StreamPlan {
  struct Parameter {
    int64_t value = 1, limit = value, step = 1;
  };

  SmallVector<NodePair> loopFusionPairs;
  llvm::MapVector<ParameterKey, Parameter, std::map<ParameterKey, unsigned>> parameters;

  std::optional<int64_t> value(ParameterKey key) const {
    auto it = parameters.find(key);
    if (it == parameters.end())
      return std::nullopt;
    return it->second.value;
  }

  void forEachAdjustment(const StreamOverrides &base, const StreamPlan *before,
                         function_ref<void(StreamField, StreamOverrides)> visit) const;
};

struct StreamScheduler {
  func::FuncOp func;
  const CsdModel &model;
  const StreamOverrides &overrides;
  StreamPlan plan;

  void groupStreams();
  LogicalResult selectAccess();
  void placeTransfers();
  LogicalResult sizeStreams();
  void fuseCompactInputs();
  LogicalResult planPrefetch();

  StringRef run() {
    groupStreams();
    if (failed(selectAccess()))
      return "epic-select-access";
    placeTransfers();
    if (failed(sizeStreams()))
      return "epic-size-streams";
    fuseCompactInputs();
    if (failed(planPrefetch()))
      return "epic-plan-prefetch";
    func.walk([](Operation *op) { op->removeAttr(annot::kNode); });
    return {};
  }
};

}

#endif
