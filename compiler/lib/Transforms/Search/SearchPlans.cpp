// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "PlanEvaluator.h"
#include "PlanSpace.h"

#include "Analysis/WorkflowGraph.h"
#include "Epic/Passes.h"
#include "Transforms/OutputFile.h"
#include "Transforms/Streams/StreamScheduler.h"

#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <map>

namespace mlir::epic {
#define GEN_PASS_DEF_SEARCHPLANS
#include "Epic/Passes.h.inc"
}

using namespace mlir;
using namespace mlir::epic;
using namespace mlir::epic::search;
namespace json = llvm::json;

namespace {

using Evaluations = std::map<Candidate, Evaluation>;
using SearchPoint = Evaluations::iterator;

StringRef moveName(MoveKind kind) {
  static constexpr StringLiteral names[] = {
      "node", "unit", "fusion", "unfusion", "loop_fusion", "loop_depth", "chunk", "num_workers", "pair"};
  static_assert(std::size(names) == unsigned(MoveKind::compositeMove) + 1);
  return names[unsigned(kind)];
}

json::Array loopFusionPairsJson(ArrayRef<NodePair> pairs) {
  json::Array found;
  for (auto [producer, consumer] : pairs)
    found.push_back(json::Array{producer, consumer});
  return found;
}

json::Array choicesJson(SearchPoint point) {
  json::Array choices;
  const auto &[candidate, result] = *point;
  const auto &plan = result.streamPlan;
  for (const auto &[key, requested] : candidate.streams.values) {
    auto value = plan ? plan->value(key) : std::nullopt;
    json::Object choice{{"field", moveName(parameterKind(key.field))},
                        {"nodes", json::Array(key.nodeNumbers)},
                        {"value", json::toJSON(value)}};
    if (key.sourceArg)
      choice["source_arg"] = *key.sourceArg;
    if (value != requested)
      choice["requested"] = requested;
    choices.push_back(std::move(choice));
  }
  return choices;
}

bool improves(const Evaluation &next, const Evaluation &base) {
  if (next.estimate.has_value() != base.estimate.has_value())
    return next.estimate.has_value();
  if (!next.estimate)
    return next.exceedsMem() && base.exceedsMem() && next.excess.penalty() < base.excess.penalty();
  const ExecutionCost &a = *next.estimate, &b = *base.estimate;
  if (a.uncosted != b.uncosted)
    return llvm::all_of(a.uncosted, [&](Location loc) { return b.uncosted.contains(loc); });
  return a.runtimeNs < b.runtimeNs;
}

struct Sweep {
  unsigned number;
  SearchPoint best;
  std::optional<MoveKind> move;

  void consider(SearchPoint point, MoveKind kind) {
    if (improves(point->second, best->second)) {
      best = point;
      move = kind;
    }
  }
};

class LocalSearch {
public:
  LocalSearch(ModuleOp module, PlanSpace &space, raw_ostream *report, unsigned maxSweeps)
      : module(module), report(report), maxSweeps(maxSweeps), space(space),
        evaluator(module.getContext(), space, report != nullptr) {}

  LogicalResult run();

private:
  LogicalResult reportFailure(Evaluation &result);
  void descend(SearchPoint &point);
  bool accept(SearchPoint &point, const Sweep &current);
  void considerAll(SearchPoint point, Sweep &current, std::optional<MoveKind> previous);
  SearchPoint evaluate(Sweep &current, Move &move);
  void retune(Sweep &current, const Evaluation &base, MoveKind kind, SearchPoint resized);
  SearchPoint tryCandidate(Candidate &&candidate, StringRef moveName, unsigned sweep);
  [[noreturn]] void reportFault(SearchPoint point) const;
  json::Object reportEntry(SearchPoint point, StringRef moveName, unsigned sweep, bool cached) const;
  json::Array placementsJson(const Candidate &candidate) const {
    json::Array placements;
    for (ComputeUnit unit : candidate.placements)
      placements.push_back(space.model.unitName(unit));
    return placements;
  }

  ModuleOp module;
  raw_ostream *report;
  unsigned maxSweeps;
  PlanSpace &space;
  PlanEvaluator evaluator;
  Evaluations evaluations;
  unsigned numSweeps = 0;
  bool hitPassCap = false;
  unsigned infeasible = 0, cacheHits = 0;
};

void LocalSearch::reportFault(SearchPoint point) const {
  const auto &[candidate, result] = *point;
  std::string placementNames;
  llvm::raw_string_ostream os(placementNames);
  os << json::Value(placementsJson(candidate));
  if (!candidate.streams.values.empty())
    os << " stating " << json::Value(choicesJson(point));
  InFlightDiagnostic error =
      mlir::emitError(module->getLoc(), "candidate ")
      << placementNames << " of snapshot " << candidate.snapshotIndex << " fails in "
      << result.failingPass << " without a rejection, a compiler fault";
  for (const Diagnostic &diag : result.diags)
    error.attachNote(diag.getLocation()) << diag.str();
  error.report();
  llvm::reportFatalInternalError("epic-search-candidates: a candidate failed without a rejection");
}

json::Object LocalSearch::reportEntry(SearchPoint point, StringRef moveName, unsigned sweep, bool cached) const {
  const auto &[candidate, result] = *point;
  json::Object line{
      {"kind", "evaluation"},
      {"index", result.index},
      {"sweep", sweep},
      {"move", moveName},
      {"cached", cached},
      {"outcome", stringifyOutcome(result.outcome)},
      {"failing_pass", result.failingPass},
      {"runtime_ns", json::toJSON(result.runtimeNs())}};
  if (!candidate.streams.values.empty())
    line["choices"] = choicesJson(point);
  if (result.exceedsMem())
    line["excess_ratio"] = result.excess.maxRatio;
  if (cached)
    return line;
  line["clone_s"] = result.cloneSeconds;
  line["refine_s"] = result.refineSeconds;
  line["lower_s"] = result.lowerSeconds;
  line["cost_s"] = result.costSeconds;
  if (!result.estimate) {
    json::Array errors;
    for (const Diagnostic &diag : result.errors())
      errors.push_back(diag.str());
    line["errors"] = std::move(errors);
  }
  return line;
}

SearchPoint LocalSearch::tryCandidate(Candidate &&candidate, StringRef moveName, unsigned sweep) {
  auto [point, added] = evaluations.try_emplace(std::move(candidate));
  auto &[plan, result] = *point;
  if (added) {
    result.index = evaluations.size();
    evaluator.evaluate(plan, result);
    if (result.outcome == Outcome::infeasible)
      ++infeasible;
  } else {
    ++cacheHits;
  }
  if (report)
    *report << json::Value(reportEntry(point, moveName, sweep, !added)) << '\n';
  if (result.outcome == Outcome::fault)
    reportFault(point);
  return point;
}

LogicalResult LocalSearch::reportFailure(Evaluation &result) {
  if (result.outcome == Outcome::malformed) {
    emitCapturedDiagnostics(module.getContext(), result.diags);
    return mlir::emitError(module.getLoc(), "the search has no starting candidate: ")
           << result.failingPass << " rejected the default decision (" << stringifyOutcome(result.outcome) << ")";
  }
  InFlightDiagnostic error =
      mlir::emitError(module.getLoc(), "no candidate of the lowered search is feasible: ")
      << evaluations.size() << " evaluated, " << infeasible << " infeasible; the current best is "
      << stringifyOutcome(result.outcome) << " in " << result.failingPass;
  auto errors = result.errors();
  if (!errors.empty())
    error << ": " << errors.begin()->str();
  for (const Diagnostic &diag : errors)
    error.attachNote(diag.getLocation()) << diag.str();
  return failure();
}

SearchPoint LocalSearch::evaluate(Sweep &current, Move &move) {
  SearchPoint result = tryCandidate(std::move(move.target), moveName(move.kind), current.number);
  if (result->second.outcome != Outcome::malformed)
    current.consider(result, move.kind);
  return result;
}

void LocalSearch::retune(Sweep &current, const Evaluation &base, MoveKind kind, SearchPoint resized) {
  const auto &[candidate, result] = *resized;
  auto moves = parameterMoves(candidate, *result.streamPlan, base.estimate ? &*base.streamPlan : nullptr);
  if (moves.empty())
    return;
  Sweep trial{++numSweeps, resized};
  for (Move &move : moves)
    evaluate(trial, move);
  if (accept(resized, trial))
    current.consider(resized, kind);
}

void LocalSearch::considerAll(SearchPoint point, Sweep &current, std::optional<MoveKind> previous) {
  SmallVector<std::pair<MoveKind, SearchPoint>> retunings;
  SmallVector<std::pair<NodePair, SearchPoint>> fusions;
  const auto &[candidate, base] = *point;
  auto moves = space.moves(candidate, base.streamPlan);
  auto rest = std::stable_partition(moves.begin(), moves.end(),
                                    [&](const Move &move) { return move.kind == previous; });
  for (auto it = moves.begin(); it != moves.end(); ++it) {
    if (it == rest && current.move)
      return;
    Move &move = *it;
    SearchPoint reached = evaluate(current, move);
    const Evaluation &result = reached->second;
    if (!result.streamPlan)
      continue;
    if (move.edge)
      fusions.emplace_back(*move.edge, reached);
    else if ((move.kind == MoveKind::node || move.kind == MoveKind::unit || move.kind == MoveKind::range) &&
             (result.estimate || result.exceedsMem()))
      retunings.emplace_back(move.kind, reached);
  }
  if (current.move)
    return;
  for (auto [kind, reached] : retunings)
    retune(current, base, kind, reached);
  if (current.move)
    return;
  for (auto [edge, reached] : fusions) {
    const auto &[plan, result] = *reached;
    for (Move &second : space.fusionMoves(plan, result.streamPlan, edge)) {
      second.kind = MoveKind::compositeMove;
      evaluate(current, second);
    }
  }
}

bool LocalSearch::accept(SearchPoint &point, const Sweep &current) {
  if (!current.move)
    return false;
  point = current.best;
  if (report)
    *report << json::Object{{"kind", "accept"},
                            {"sweep", current.number},
                            {"move", moveName(*current.move)},
                            {"runtime_ns", json::toJSON(point->second.runtimeNs())}} << '\n';
  return true;
}

void LocalSearch::descend(SearchPoint &point) {
  std::optional<MoveKind> previous;
  for (unsigned pass = 0; pass < maxSweeps; ++pass) {
    Sweep current{++numSweeps, point};
    considerAll(point, current, previous);
    if (!accept(point, current))
      return;
    previous = current.move;
  }
  hitPassCap = true;
}

LogicalResult LocalSearch::run() {
  SearchPoint best = tryCandidate(space.seed(), "seed", numSweeps);
  if (best->second.outcome == Outcome::malformed)
    return reportFailure(best->second);
  descend(best);

  auto &[chosen, result] = *best;
  if (report)
    *report << json::Object{
        {"kind", "search"},
        {"evaluations", evaluations.size()},
        {"cache_hits", cacheHits},
        {"sweeps", numSweeps},
        {"capped", hitPassCap},
        {"runtime_ns", json::toJSON(result.runtimeNs())},
        {"fusions", space.numFusions(chosen)},
        {"rejected_loop_fusions", loopFusionPairsJson(chosen.streams.rejectedLoopFusions)},
        {"choices", choicesJson(best)},
        {"placements", placementsJson(chosen)}} << '\n';

  if (!result.estimate)
    return reportFailure(result);

  OwningOpRef<ModuleOp> accepted = space.takePlaced(chosen);
  auto func = llvm::getSingleElement(accepted->getOps<func::FuncOp>());
  StreamScheduler scheduler{func, space.model, chosen.streams};
  if (!scheduler.run().empty())
    return failure();
  module->setAttrs((*accepted)->getAttrDictionary());
  module.getBodyRegion().takeBody(accepted->getBodyRegion());
  result.estimate->writeTo(module);
  return success();
}

struct SearchPlansPass : public epic::impl::SearchPlansBase<SearchPlansPass> {
  using SearchPlansBase::SearchPlansBase;

  void runOnOperation() override {
    const CsdModel &model = csdModel(&getContext());
    ModuleOp module = getOperation();
    if (!llvm::hasSingleElement(module.getOps<func::FuncOp>()) || !module.getOps<ProgramOp>().empty()) {
      module.emitError("scheduling requires exactly one workflow function per module");
      return signalPassFailure();
    }
    if (failed(checkScheduleInput(lookupProfile(&getContext()), module)))
      return signalPassFailure();
    module->setAttr(annot::kCsdModel, StringAttr::get(&getContext(), model.getName()));
    auto reportOut = openOutput(module, report);
    if (failed(reportOut))
      return signalPassFailure();
    bool joint = strategy == SearchStrategy::joint;
    auto space = PlanSpace::build(module.clone(), model, joint);
    if (failed(space))
      return signalPassFailure();

    // Rejected candidates are part of the report even when no plan is feasible.
    if (*reportOut)
      (*reportOut)->keep();
    raw_ostream *out = *reportOut ? &(*reportOut)->os() : nullptr;
    LocalSearch search(module, *space, out, maxSweeps);
    if (failed(search.run()))
      signalPassFailure();
  }
};

}
