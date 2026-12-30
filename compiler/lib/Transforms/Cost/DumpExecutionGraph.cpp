// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "ExecutionGraph.h"
#include "Epic/CsdModel.h"

#include "Epic/Passes.h"

#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir {
namespace epic {
#define GEN_PASS_DEF_DUMPEXECUTIONGRAPH
#include "Epic/Passes.h.inc"
}
}

using namespace mlir;
using namespace mlir::epic;
namespace json = llvm::json;
using cost::Event;
using cost::Multiplicity;
using cost::toNanoseconds;

namespace {

json::Object trafficRecord(const Traffic &traffic) {
  json::Object record;
  for (auto [name, field] : Traffic::fields)
    record[name] = traffic.*field;
  return record;
}

void writeExecutionGraph(const cost::ExecutionGraph &graph, const cost::RuntimeEstimate &estimate,
                         const CsdModel &model, raw_ostream &out) {
  ProgramOp program = graph.program;
  DenseMap<Operation *, unsigned> preorder;
  program.walk<WalkOrder::PreOrder>([&](Operation *op) { preorder.try_emplace(op, preorder.size()); });
  auto emit = [&](json::Object record) {
    record["entry"] = program.getSymName();
    out << json::Value(std::move(record)) << "\n";
  };
  int64_t taskEdges = 0;
  for (const cost::TaskNode &task : graph.tasks)
    taskEdges += task.after.size();
  int64_t edges = 0;
  for (const Event &event : graph.events)
    edges += event.after.size();
  emit(json::Object{{"kind", "program"},
                    {"tasks", int64_t(graph.tasks.size())},
                    {"task_edges", taskEdges},
                    {"regions", int64_t(graph.regions.size())},
                    {"events", int64_t(graph.events.size())},
                    {"edges", edges}});
  for (auto [idx, task] : llvm::enumerate(graph.tasks))
    emit(json::Object{{"kind", "task"},
                      {"task", int64_t(idx)},
                      {"name", cast<TaskOp>(graph.regions[task.region].op).getSymName()},
                      {"unit", model.unitName(graph.regions[task.region].unit)},
                      {"region", task.region},
                      {"after", json::Array(task.after)}});
  for (auto [idx, region] : llvm::enumerate(graph.regions)) {
    json::Object record{
        {"kind", "region"},
        {"region", int64_t(idx)},
        {"region_kind", cost::Region::kKindNames[region.kind]},
        {"op", region.op->getName().getStringRef()},
        {"parent", json::toJSON(region.parent)},
        {"times", region.local.count},
        {"multiplicity", Multiplicity::kExactnessNames[region.local.exactness]}};
    if (region.guardBranch) {
      auto [guard, side] = *region.guardBranch;
      record["guard"] = guard;
      record["branch"] = side;
      const auto &condition = graph.guards[guard];
      bool fixed = condition.kind == cost::Guard::rate;
      record["weight"] = fixed ? nullptr : json::toJSON(condition.fractionOf(side));
      record["rate"] = fixed ? json::toJSON(condition.fractionOf(side)) : nullptr;
    }
    if (isa<PipelinedForOp>(region.op))
      record["pipelined"] = true;
    if (region.kind == cost::Region::launch)
      record["num_workers"] = *region.numWorkers;
    emit(std::move(record));
  }
  for (auto [idx, event] : llvm::enumerate(graph.events)) {
    bool sized = event.movesBytes() && event.sizeExactness != Multiplicity::unknown;
    json::Object record{
        {"kind", "event"},
        {"event", int64_t(idx)},
        {"event_kind", Event::kKindNames[event.kind]},
        {"unit", model.unitSpec(event.demand.unit).kindName()},
        {"op", event.op->getName().getStringRef()},
        {"preorder", preorder.at(event.op)},
        {"region", event.region},
        {"bytes", sized ? json::Value(event.bytes) : nullptr},
        {"demand", trafficRecord(event.demand.bytes)},
        {"exact", sized ? json::Value(event.sizeExactness != Multiplicity::bounded) : nullptr},
        {"after", json::Array(event.after)}};
    if (event.kind == Event::compute)
      record["flops"] = json::toJSON(event.demand.compute.flops);
    if (event.lead > 0)
      record["lead"] = event.lead;
    emit(std::move(record));
  }
  json::Object runtime{
      {"kind", "runtime"},
      {"makespan_ns", toNanoseconds(estimate.runtime)},
      {"unknown_regions", json::Array(graph.unknownRegions)},
      {"unsized_events", int64_t(graph.unsizedEvents.size())}};
  for (auto [name, field] : PhaseTimes::fields)
    runtime[(name + "_ns").str()] = toNanoseconds(estimate.busyTime.*field);
  for (auto [name, seconds] : llvm::zip(Multiplicity::kExactnessNames, estimate.timeByExactness))
    runtime[(name + "_ns").str()] = toNanoseconds(seconds);
  emit(std::move(runtime));
}

struct DumpExecutionGraphPass : public epic::impl::DumpExecutionGraphBase<DumpExecutionGraphPass> {
  using DumpExecutionGraphBase::DumpExecutionGraphBase;

  void runOnOperation() override {
    const CsdModel &model = csdModel(&getContext());
    for (auto program : getOperation().getOps<ProgramOp>()) {
      cost::ExecutionGraph graph = extractExecutionGraph(program, model);
      FailureOr<cost::RuntimeEstimate> estimate = estimateRuntime(graph, model, true);
      if (failed(estimate))
        return signalPassFailure();
      writeExecutionGraph(graph, *estimate, model, llvm::outs());
    }
  }
};

}
