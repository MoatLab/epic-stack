// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "Epic/CsdModel.h"
#include "ConfigJson.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/JSON.h"
#include "llvm/TargetParser/RISCVISAInfo.h"
#include "llvm/TargetParser/Triple.h"

using namespace mlir;
using namespace mlir::epic;

namespace mlir {
namespace epic {
namespace json = llvm::json;

static bool fromJSON(const json::Value &value, SystolicArray &array, json::Path path) {
  JsonObject object(value, path);
  return object && object.map("edge", array.edge) && object.map("count", array.count) && object.finish();
}

static bool fromJSON(const json::Value &value, LlvmTarget &target, json::Path path) {
  JsonObject object(value, path);
  return object && object.map("triple", target.triple) && object.mapOptional("features", target.features) &&
         object.mapOptional("abi", target.abi) && object.finish();
}

static bool fromJSON(const json::Value &value, ComputeUnitSpec::Kind &kind, json::Path path) {
  std::optional<StringRef> spelling = value.getAsString();
#define EPIC_RT_UNIT(CONSTANT, known, number)                                \
  if (spelling == #known) {                                                    \
    kind = ComputeUnitSpec::Kind::known;                                       \
    return true;                                                               \
  }
#include "epic_rt_abi.def"
#define EPIC_RT_UNIT(CONSTANT, known, number) " \"" #known "\""
  path.report("expected one of"
#include "epic_rt_abi.def"
  );
  return false;
}

static bool readFlashPath(const json::Value &value, json::Path path, FlashPath &access, Flash &flash) {
  JsonObject object(value, path);
  std::string kind;
  if (!object || !object.map("name", access.name) || !object.map("kind", kind))
    return false;
  if (kind == "ftl")
    return object.map("queue_depth", flash.ftlQueueDepth) && object.map("read_overhead", flash.ftlReadOverhead) &&
           object.finish();
  if (kind == "direct")
    return object.map("num_buffers", access.directBuffers.emplace()) && object.finish();
  path.field("kind").report("expected \"ftl\" or \"direct\"");
  return false;
}

static bool fromJSON(const json::Value &value, ComputeUnitSpec &spec, json::Path path) {
  JsonObject object(value, path);
  return object && object.map("name", spec.name) && object.map("control", spec.control) &&
         object.mapObject("kernel", [&](JsonObject &kernel) {
           return kernel.map("copies_buffers", spec.kernelCopiesBuffers);
         }) && object.map("num_cores", spec.numCores) &&
         object.map("throughput", spec.denseThroughput) &&
         object.map("vector_throughput", spec.vectorThroughput) &&
         object.map("systolic_array", spec.systolicArray) && object.map("element_types", spec.elemTypes) &&
         object.map("flash_path", spec.flashPath.name) && object.map("backend", spec.backend) &&
         object.map("target", spec.llvmTarget) && object.map("launch_overhead", spec.launchOverhead) &&
         object.map("kind", spec.kind) &&
         object.mapOptionalObject("local", [&](JsonObject &local) {
           auto &memory = spec.local.emplace();
           return local.map("capacity", memory.capacity) && local.map("bw", memory.bandwidth) &&
                  local.map("dma_overhead", memory.dmaOverhead);
         }) && object.mapOptionalObject("core", [&](JsonObject &core) {
           auto &timing = spec.core.emplace();
           double bandwidth;
           if (!core.map("register_bytes", timing.registerBytes) || !core.map("load_bw", bandwidth))
             return false;
           if (!(bandwidth > 0)) {
             path.field("core").field("load_bw").report("expected positive bandwidth");
             return false;
           }
           timing.loadByte = 1.0 / bandwidth;
           return core.map("instruction_time", timing.instruction) &&
                  core.mapObject("calls", [&](JsonObject &calls) {
                    return calls.map("flash", timing.flashCall) && calls.map("dma", timing.dmaCall);
                  });
         }) && object.finish();
}

}
}

static constexpr Bytes kWidestElemBytes = 8;

static constexpr StringLiteral kEmptyFieldPhrase = "has no non-empty string '";

namespace {
struct ModelFileChecker {
  StringRef path;
  function_ref<InFlightDiagnostic()> emitError;
  llvm::StringMap<std::optional<int64_t>> directBuffers{};

  InFlightDiagnostic error(StringRef what) const {
    return emitError() << "CSD model '" << path << "' " << what;
  }
  LogicalResult positive(double value, StringRef key, StringRef where) const {
    if (value > 0.0)
      return success();
    return error("states a non-positive '") << key << "' of " << value << " in " << where;
  }
  LogicalResult nonNegative(double value, StringRef key, StringRef where) const {
    if (value >= 0.0)
      return success();
    return error("states a negative '") << key << "' of " << value << " in " << where;
  }
  LogicalResult atLeast(int64_t value, int64_t minimum, StringRef key, StringRef where) const {
    if (value >= minimum)
      return success();
    return error("states '") << key << "' as " << value << " in " << where
                             << ", below the minimum of " << minimum;
  }
  LogicalResult present(bool isPresent, StringRef reason, StringRef key, StringRef where) const {
    if (isPresent)
      return success();
    return error(reason) << key << "' in " << where;
  }

  LogicalResult checkFlashPaths(ArrayRef<FlashPath> paths, const Flash &flash, FlashPath &taskPath);
  LogicalResult checkTarget(ComputeUnitSpec &spec) const;
  LogicalResult checkUnitSpecs(MutableArrayRef<ComputeUnitSpec> specs, ComputeUnit &control,
                               const CsdModel &model) const;
  LogicalResult checkMemAndFlash(const CsdModel &model) const;
};
}

LogicalResult ModelFileChecker::checkFlashPaths(ArrayRef<FlashPath> paths, const Flash &flash,
                                                FlashPath &taskPath) {
  unsigned ftlCount = 0;
  for (const FlashPath &flashPath : paths) {
    if (failed(present(!flashPath.name.empty(), kEmptyFieldPhrase, "name", "a 'flash_paths' entry")))
      return failure();
    if (!directBuffers.try_emplace(flashPath.name, flashPath.directBuffers).second)
      return error("declares flash path '") << flashPath.name << "' twice";
    std::string where = "flash path '" + flashPath.name + "'";
    if (flashPath.isDirect()) {
      if (failed(atLeast(*flashPath.directBuffers, 2, "num_buffers", where)))
        return failure();
    } else {
      ++ftlCount;
      taskPath = flashPath;
    }
  }
  if (ftlCount != 1)
    return error("states 'kind: ftl' on ")
           << ftlCount << " flash paths; exactly one path is read from a task body";
  std::string where = "flash path '" + taskPath.name + "'";
  if (failed(atLeast(flash.ftlQueueDepth, 1, "queue_depth", where)))
    return failure();
  return nonNegative(flash.ftlReadOverhead, "read_overhead", where);
}

LogicalResult ModelFileChecker::checkTarget(ComputeUnitSpec &spec) const {
  LlvmTarget &target = *spec.llvmTarget;
  llvm::Triple triple(target.triple);
  if (!triple.isArch64Bit())
    return error("states 'target.triple' as '")
           << target.triple << "' in unit '" << spec.name << "', which names no 64-bit architecture LLVM knows";
  if (!triple.isRISCV())
    return success();

  SmallVector<StringRef> featureNames;
  StringRef(target.features).split(featureNames, ',', -1, false);
  std::vector<std::string> features(featureNames.begin(), featureNames.end());
  auto isa = llvm::RISCVISAInfo::parseFeatures(64, features);
  if (!isa)
    return error("states 'target.features' as '")
           << target.features << "' in unit '" << spec.name
           << "', which LLVM reads as no RISC-V ISA: " << llvm::toString(isa.takeError());
  auto extensions = llvm::make_first_range((*isa)->getExtensions());
  target.isa = "rv" + std::to_string((*isa)->getXLen()) + llvm::join(extensions, "_");
  target.minVectorBits = (*isa)->getMinVLen();
  if (spec.core && spec.core->registerBytes != target.minVectorBits / 8)
    return error("states 'core.register_bytes' as ")
           << spec.core->registerBytes << " in unit '" << spec.name
           << "', and its 'target.features' give vector registers of " << target.minVectorBits << " bits";
  return success();
}

LogicalResult ModelFileChecker::checkUnitSpecs(MutableArrayRef<ComputeUnitSpec> specs, ComputeUnit &control,
                                               const CsdModel &model) const {
  llvm::StringSet<> names;
  llvm::StringMap<StringRef> unitByKind;
  unsigned numControls = 0;
  for (auto [idx, spec] : llvm::enumerate(specs)) {
    if (failed(present(!spec.name.empty(), kEmptyFieldPhrase, "name", "a 'compute_units' entry")))
      return failure();
    if (!names.insert(spec.name).second)
      return error("declares unit '") << spec.name << "' twice";
    // Resource rows and dispatch tables use kind as the runtime unit ID.
    auto [first, inserted] = unitByKind.try_emplace(spec.kindName(), spec.name);
    if (!inserted)
      return error("declares kind '") << spec.kindName() << "' for both unit '" << first->second
                                      << "' and unit '" << spec.name << "'";

    std::string where = ("unit '" + spec.name + "'");
    auto path = directBuffers.find(spec.flashPath.name);
    if (path == directBuffers.end())
      return error("states 'flash_path' as '")
             << spec.flashPath.name << "' in " << where << ", which names no record of 'flash_paths'";
    spec.flashPath.directBuffers = path->second;
    if (spec.control) {
      ++numControls;
      control = ComputeUnit(idx);
    }
    if (spec.systolicArray && !spec.vectorThroughput)
      return error("states 'systolic_array' without 'vector_throughput' in ") << where;
    if (!spec.systolicArray && spec.vectorThroughput)
      return error("states 'vector_throughput' without 'systolic_array' in ") << where;
    if (const auto &array = spec.systolicArray) {
      if (failed(positive(*spec.vectorThroughput, "vector_throughput", where)) ||
          failed(atLeast(array->edge, 1, "systolic_array.edge", where)) ||
          failed(atLeast(array->count, 1, "systolic_array.count", where)))
        return failure();
    }
    if (failed(atLeast(spec.numCores, 0, "num_cores", where)) ||
        failed(positive(spec.denseThroughput, "throughput", where)) ||
        failed(present(!spec.elemTypes.empty(), "states an empty '", "element_types", where)) ||
        failed(nonNegative(spec.launchOverhead, "launch_overhead", where)))
      return failure();
    if (const auto &local = spec.local) {
      if (failed(atLeast(local->capacity, 1, "local.capacity", where)) ||
          failed(positive(local->bandwidth, "local.bw", where)) ||
          failed(nonNegative(local->dmaOverhead, "local.dma_overhead", where)))
        return failure();
    }
    if (const auto &core = spec.core) {
      if (failed(atLeast(core->registerBytes, 1, "core.register_bytes", where)) ||
          failed(nonNegative(core->instruction, "core.instruction_time", where)) ||
          failed(nonNegative(core->flashCall, "core.calls.flash", where)) ||
          failed(nonNegative(core->dmaCall, "core.calls.dma", where)))
        return failure();
    }
    if (spec.backend && spec.backend != kLlvmBackend && spec.backend != kOnnxBackend)
      return error("states 'backend' as '")
             << *spec.backend << "' in " << where << ", expected '"
             << kLlvmBackend << "' or '" << kOnnxBackend << "'";
    if (spec.llvmTarget && spec.backend != kLlvmBackend)
      return error("states 'target' in ") << where << ", whose backend is not '" << kLlvmBackend
                                          << "', the one backend that reads it";
    if (spec.llvmTarget && failed(checkTarget(spec)))
      return failure();
    if (spec.flashPath.isDirect() && !spec.isDisabled() && spec.numCores != model.flash().channels)
      return error("states 'num_cores' as ")
             << spec.numCores << " in " << where << ", and 'flash' has " << model.flash().channels
             << " channels; through flash path '" << spec.flashPath.name
             << "' the unit needs one core per channel or none";
  }

  if (numControls != 1)
    return error("states 'control: true' on ")
           << numControls << " units; exactly one unit runs every task body";

  if (model.enabledUnits().empty())
    return error("gives every unit 'num_cores: 0', which disables all of them");
  if (specs[control.index()].isDisabled())
    return error("states 'num_cores' as 0 in unit '")
           << specs[control.index()].name << "', which states 'control: true'";
  return success();
}

LogicalResult ModelFileChecker::checkMemAndFlash(const CsdModel &model) const {
  const Flash &flash = model.flash();
  if (failed(positive(model.slmBandwidth(), "slm_bw", "'memory'")) ||
      failed(positive(model.linkBandwidth(), "pcie_bw", "'memory'")) ||
      failed(positive(flash.bandwidthPerChannel, "bw_per_channel", "'flash'")) ||
      failed(positive(flash.readLatency, "read_latency", "'flash'")) ||
      failed(atLeast(model.slmCapacity(), 1, "slm_capacity", "'memory'")) ||
      failed(atLeast(flash.channels, 1, "channels", "'flash'")) ||
      failed(atLeast(flash.diesPerChannel, 1, "chips_per_channel", "'flash'")) ||
      failed(atLeast(flash.pageBytes, kWidestElemBytes, "page_bytes", "'flash'")) ||
      failed(nonNegative(flash.commandOverhead, "command_overhead", "'flash'")))
    return failure();
  return success();
}

FailureOr<CsdModel> CsdModel::loadFile(StringRef path, function_ref<InFlightDiagnostic()> emitError) {
  ModelFileChecker checker{path, emitError};
  CsdModel model;
  Flash &flash = model.storage;
  std::string provenance;
  SmallVector<FlashPath> paths;
  auto read = [&](JsonObject &object) {
    return object.map("name", model.name) && object.map("source", provenance) &&
           object.mapArray("flash_paths", [&](const json::Value &entry, json::Path at) {
             return readFlashPath(entry, at, paths.emplace_back(), flash);
           }) && object.map("compute_units", model.specs) &&
           object.mapObject("memory", [&](JsonObject &memory) {
             return memory.map("slm_bw", model.slmRate) && memory.map("pcie_bw", model.linkRate) &&
                    memory.map("slm_capacity", model.slmBytes);
           }) && object.mapObject("flash", [&](JsonObject &config) {
             return config.map("channels", flash.channels) && config.map("chips_per_channel", flash.diesPerChannel) &&
                    config.map("page_bytes", flash.pageBytes) && config.map("bw_per_channel", flash.bandwidthPerChannel) &&
                    config.map("read_latency", flash.readLatency) && config.map("command_overhead", flash.commandOverhead);
           });
  };
  if (auto err = readJsonFile(path, read))
    return checker.error(llvm::toString(std::move(err)));
  for (ComputeUnit unit : model.units())
    if (!model.unitSpec(unit).isDisabled())
      model.enabled.push_back(unit);
  if (failed(checker.present(!model.name.empty(), kEmptyFieldPhrase, "name", "the model")) ||
      failed(checker.present(!provenance.empty(), kEmptyFieldPhrase, "source", "the model")) ||
      failed(checker.checkFlashPaths(paths, flash, model.taskPath)) ||
      failed(checker.checkMemAndFlash(model)) ||
      failed(checker.checkUnitSpecs(model.specs, model.control, model)))
    return failure();

  return model;
}
