// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "Epic/Passes.h"

#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "llvm/Support/JSON.h"

using namespace mlir;
using namespace mlir::epic;

namespace {

struct Phase {
  StringLiteral id;
  StringLiteral title;
  StringLiteral passes;
};

const Phase kPhases[] = {
    {"normalize", "Normalize and annotate",
     "cse,epic-normalize-workflow,epic-verify-normalized,scf-for-loop-canonicalization,canonicalize,cse"},
    {"schedule", "Schedule by search", ""},
    {"tasks", "Program and task construction",
     "epic-task-construction,cse,epic-form-graph-kernels"},
    {"bufferize", "Bufferization",
     "epic-resolve-dims,epic-bufferize,cse,"
     "canonicalize{max-iterations=1 region-simplify=disabled},epic-insert-mutex"},
    {"flash", "Flash access and kernel formation",
     "epic-lower-streams,epic-lower-flash-access,epic-resolve-dims,"
     "canonicalize{max-iterations=1 region-simplify=disabled},epic-plan-storage,epic-outline-kernels"},
    {"latency", "Latency hiding", "epic.program(epic.task(epic-sink-kernel-awaits))"},
    {"layout", "Memory capacity checks", "epic-verify-resources"},
    {"backend", "LLVM lowering for a unit (target=<unit>, host=<bool>)", ""},
};

std::string pipelineName(const Phase &phase) { return ("epic-phase-" + phase.id).str(); }

const Phase &phaseNamed(StringRef id) {
  return *llvm::find_if(kPhases, [&](const Phase &phase) { return phase.id == id; });
}

void addPasses(OpPassManager &pm, StringRef passes) {
  if (failed(parsePassPipeline(passes, pm)))
    llvm::report_fatal_error("cannot build Epic pipeline " + passes);
}

}

void mlir::epic::buildCandidatePipeline(OpPassManager &pm) {
  addPasses(pm, "epic-phase-tasks,epic-phase-bufferize,epic-phase-flash,"
                "epic-check-onnx-kernels,epic-phase-latency,"
                "epic-phase-layout,epic-check-llvm-bodies");
}

void mlir::epic::writePhases(raw_ostream &os) {
  llvm::json::Array phases;
  for (const Phase &phase : kPhases)
    phases.push_back(
        llvm::json::Object{{"id", phase.id},
                           {"title", phase.title},
                           {"pipeline", pipelineName(phase)}});
  os << llvm::json::Value(std::move(phases)) << "\n";
}

void mlir::epic::registerPipelines() {
  for (const Phase &phase : kPhases)
    if (!phase.passes.empty())
      PassPipelineRegistration<>(
          pipelineName(phase), (phase.title + ": " + phase.passes).str(),
          [&phase](OpPassManager &pm) { addPasses(pm, phase.passes); });

  PassPipelineRegistration<>(
      "epic-lower-candidate",
      "Lower a candidate, checking ONNX kernels after flash lowering and LLVM bodies after layout",
      buildCandidatePipeline);

  auto registerPhase = [](StringRef id, const PassRegistryFunction &build) {
    const Phase &phase = phaseNamed(id);
    registerPassPipeline(pipelineName(phase), phase.title, build,
                         [](function_ref<void(const mlir::detail::PassOptions &)>) {});
  };
  registerPhase("schedule", [](OpPassManager &pm, StringRef options, auto error) {
    pm.addPass(createPrepareStreams());
    return PassInfo::lookup("epic-search-candidates")->addToPipeline(pm, options, error);
  });
  registerPhase("backend", [](OpPassManager &pm, StringRef options, auto error) {
    if (failed(PassInfo::lookup("epic-lower-to-llvm")->addToPipeline(pm, options, error)))
      return failure();
    addPasses(pm, "epic-shape-reductions,func.func(convert-linalg-to-loops),epic-widen-boolean-buffers,"
                  "convert-scf-to-cf,expand-strided-metadata,lower-affine,canonicalize,cse,"
                  "convert-to-llvm,reconcile-unrealized-casts");
    return success();
  });
}
