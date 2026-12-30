// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "Epic/Profile.h"
#include "Epic/EpicDialect.h"
#include "Epic/Passes.h"
#include "Epic/CsdModel.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/InitAllDialects.h"
#include "mlir/InitAllExtensions.h"
#include "mlir/InitAllPasses.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/FileUtilities.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/ToolOutputFile.h"
#include "llvm/Support/raw_ostream.h"

#include <memory>
#include <string>
#include <utility>

using namespace mlir;

static llvm::cl::opt<std::string> csdModelOption(
    "csd-model",
    llvm::cl::desc("Path to the CSD machine model JSON. Required: there is "
                   "no default machine."),
    llvm::cl::value_desc("path"));

static llvm::cl::opt<std::string> profileOption(
    "profile",
    llvm::cl::desc("Path to the workload profile JSON: one size per "
                   "epic.param name, read by every pass of the run. Without "
                   "one, a dimension size stated over a name has no figure."),
    llvm::cl::value_desc("path"));

static llvm::cl::opt<bool>
    listPhasesOption("list-phases", llvm::cl::desc("Write the phases in run order as JSON and exit"));

static llvm::cl::opt<bool>
    buildInfoOption("build-info", llvm::cl::desc("Write compiler build information as JSON and exit"));

static llvm::cl::opt<bool> listResourcesOption(
    "list-resources", llvm::cl::desc("Write the --csd-model's units, resource rows and work "
                                     "table as JSON and exit"));

namespace {
struct ModelExtension : DialectExtension<ModelExtension, epic::EpicDialect> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ModelExtension)

  ModelExtension(std::shared_ptr<const epic::CsdModel> model, std::shared_ptr<const epic::Profile> profile)
      : model(std::move(model)), profile(std::move(profile)) {}
  void apply(MLIRContext *, epic::EpicDialect *dialect) const final {
    dialect->csdModel = model;
    dialect->profile = profile;
  }
  std::shared_ptr<const epic::CsdModel> model;
  std::shared_ptr<const epic::Profile> profile;
};

struct PrintPhasePass : PassWrapper<PrintPhasePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PrintPhasePass)

  StringRef getArgument() const final { return "epic-print-phase"; }
  StringRef getDescription() const final {
    return "End a driver phase with NUL-delimited IR and diagnostics";
  }
  void runOnOperation() final {
    llvm::json::Object metadata;
    if (auto estimate = getOperation()->getAttrOfType<DictionaryAttr>(epic::annot::kRuntimeEstimate)) {
      metadata["degraded"] = cast<BoolAttr>(estimate.get("degraded")).getValue();
      metadata["makespan_ns"] = cast<IntegerAttr>(estimate.get("makespan_ns")).getInt();
    }
    llvm::outs() << std::move(metadata) << '\n';
    getOperation().print(llvm::outs());
    llvm::outs() << '\n' << '\0';
    llvm::outs().flush();
    llvm::errs() << '\0';
    markAllAnalysesPreserved();
  }
};

struct CheckModelPass : PassWrapper<CheckModelPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CheckModelPass)

  CheckModelPass(std::string modelPath, std::string modelName)
      : modelPath(std::move(modelPath)), modelName(std::move(modelName)) {}
  StringRef getArgument() const final { return "epic-refuse-other-model"; }
  void runOnOperation() final {
    auto recorded = getOperation()->getAttrOfType<StringAttr>(epic::annot::kCsdModel);
    if (!recorded || recorded.getValue() == modelName)
      return;
    getOperation().emitError("the module was scheduled with machine model '")
        << recorded.getValue() << "', and --csd-model '" << modelPath << "' is machine model '" << modelName
        << "'; pass the model the module was scheduled with";
    signalPassFailure();
  }
  std::string modelPath, modelName;
};

constexpr int kRefused = 1;
constexpr int kRequestFailed = 2;
}

int main(int argc, char **argv) {
  mlir::DialectRegistry registry;
  epic::registerValueBoundsModels(registry);
  mlir::registerAllDialects(registry);
  mlir::registerAllExtensions(registry);
  mlir::registerAllPasses();
  PassRegistration<PrintPhasePass>();
  registry.insert<epic::EpicDialect>();

  epic::registerEpicTransformsPasses();
  epic::registerPipelines();

  auto [inputFilename, outputFilename] = mlir::registerAndParseCLIOptions(
      argc, argv, "Epic MLIR optimizer driver\n", registry);

  if (buildInfoOption) {
    llvm::outs() << llvm::json::Object{{"build_type", EPIC_BUILD_TYPE}, {"llvm", LLVM_VERSION_STRING}} << "\n";
    return 0;
  }
  if (listPhasesOption) {
    epic::writePhases(llvm::outs());
    return 0;
  }

  MLIRContext diagCtx;
  auto report = [&]() -> InFlightDiagnostic { return mlir::emitError(UnknownLoc::get(&diagCtx)); };
  for (llvm::cl::opt<std::string> *option : {&csdModelOption, &profileOption})
    if (option->getNumOccurrences() > 1) {
      report() << "--" << option->ArgStr << " is given " << option->getNumOccurrences() << " times; name one";
      return kRequestFailed;
    }

  if (!csdModelOption.getNumOccurrences()) {
    report() << "no CSD model is given; pass --csd-model=<path>";
    return kRequestFailed;
  }
  FailureOr<epic::CsdModel> loaded = epic::CsdModel::loadFile(csdModelOption, report);
  if (failed(loaded))
    return kRequestFailed;
  if (listResourcesOption) {
    loaded->writeResources(llvm::outs());
    return 0;
  }
  auto model = std::make_shared<const epic::CsdModel>(std::move(*loaded));

  std::shared_ptr<const epic::Profile> profile;
  if (profileOption.getNumOccurrences()) {
    FailureOr<epic::Profile> loadedProfile = epic::Profile::loadFile(profileOption, report);
    if (failed(loadedProfile))
      return kRequestFailed;
    profile = std::make_shared<const epic::Profile>(std::move(*loadedProfile));
  }

  registry.addExtension(TypeID::get<ModelExtension>(), std::make_unique<ModelExtension>(model, profile));

  MlirOptMainConfig requested = MlirOptMainConfig::createFromCLOptions();
  MlirOptMainConfig config = requested;
  config.setPassPipelineSetupFn(
      [requested, path = std::string(csdModelOption), name = model->getName().str()](PassManager &pm) {
        pm.addPass(std::make_unique<CheckModelPass>(path, name));
        return requested.setupPassPipeline(pm);
      });

  std::string errorMsg;
  std::unique_ptr<llvm::MemoryBuffer> input = openInputFile(inputFilename, &errorMsg);
  if (!input) {
    llvm::errs() << errorMsg << "\n";
    return kRequestFailed;
  }
  std::unique_ptr<llvm::ToolOutputFile> output = openOutputFile(outputFilename, &errorMsg);
  if (!output) {
    llvm::errs() << errorMsg << "\n";
    return kRequestFailed;
  }
  if (failed(MlirOptMain(output->os(), std::move(input), registry, config)))
    return kRefused;
  output->keep();
  return 0;
}
