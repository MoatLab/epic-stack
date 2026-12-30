// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "Emit.h"
#include "Transforms/OutputFile.h"
#include "Transforms/Target.h"

#include "Epic/EpicKernelAbi.h"
#include "Epic/Passes.h"
#include "epic_rt.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir {
namespace epic {
#define GEN_PASS_DEF_EMITPROGRAM
#include "Epic/Passes.h.inc"
}
}

using namespace mlir;
using namespace mlir::epic;
using runtime::ProgramLayout;
namespace json = llvm::json;

namespace {

StringRef operandKindSpelling(Type type) {
  if (isa<MemRefType>(type))
    return "EPIC_OPERAND_MEMREF";
  if (isa<IndexType>(type))
    return "EPIC_OPERAND_INDEX";
  if (isa<FloatType>(type))
    return "EPIC_OPERAND_FLOAT";
  return "EPIC_OPERAND_INTEGER";
}

void printCArray(raw_ostream &os, const Twine &decl, size_t count, function_ref<void()> rows) {
  os << decl << "[" << std::max<size_t>(count, 1) << "] = {\n";
  if (count)
    rows();
  else
    os << "  {0},\n";
  os << "};\n";
}

void printRuntimeDescriptor(raw_ostream &os, const ProgramLayout &layout, StringRef kernelTables) {
  ProgramOp program = layout.program;
  const auto &model = layout.model;
  StringRef name = program.getSymName();
  int64_t numNodes = llvm::count_if(program.getOps<TaskOp>(), isInteriorTask);
  int64_t kernelWorkers = 0, numDispatches = 0;
  program.walk([&](DispatchKernelOp dispatch) {
    kernelWorkers = std::max<int64_t>(kernelWorkers, dispatch.getSubmitCount());
    ++numDispatches;
  });
  os << "\n/* Program @" << name << ". */\n"
     << "void " << runtime::execSymbol(name) << "(intptr_t instance);\n";
  printCArray(os, "\nstatic const EpicParamDesc " + name + "_params", layout.numParams, [&] {
    for (SlotOp slot : layout.params()) {
      os << "  {.space = " << runtime::paramSpace(slot, model);
      if (slot.isResult())
        os << ", .result = true";
      if (slot.isHostBuffer())
        os << ", .temporary = true";
      os << "} /* " << slot.getSymName() << " */,\n";
    }
  });

  const ComputeUnitSpec &controlSpec = model.unitSpec(model.controlUnit());
  os << "\nconst EpicProgramDesc " << name << "_program = {\n"
     << "  .program = \"" << name << "\",\n"
     << "  .model = \"" << model.getName() << "\",\n"
     << "  .page_bytes = " << model.flash().pageBytes << ",\n"
     << "  .exec = " << runtime::execSymbol(name) << ",\n"
     << "  .abi_version = EPIC_PROGRAM_ABI_VERSION,\n"
     << "  .num_params = " << layout.numParams << ",\n"
     << "  .params = " << name << "_params,\n"
     << "  .data_bytes = " << layout.dataBytes() << ",\n"
     << "  .num_nodes = " << numNodes << ",\n"
     << "  .frame_bytes = " << layout.frame.size() * sizeof(EpicByteBuffer)
     << ",\n"
     << "  .kernel_workers = " << kernelWorkers << ",\n"
     << "  .kernel_queue_depth = " << numDispatches << ",\n"
     << "  .kernel_unit_id = " << controlSpec.constantName() << ",\n"
     << "  .kernels = {\n" << kernelTables << "  },\n};\n";
}

void printKernelLayouts(raw_ostream &os, ArrayRef<KernelOp> kernels, const ComputeUnitSpec &spec) {
  std::string rows;
  llvm::raw_string_ostream layouts(rows);
  for (KernelOp kernel : kernels) {
    std::string symbol = kernel_abi::loweredSymbol(kernel);
    auto types = kernel.getDispatchOperandTypes();
    kernel_abi::RecordLayout layout(types);
    printCArray(os, "\nstatic const EpicRecordOperand " + symbol + "_record_operands", types.size(), [&] {
      for (auto [type, word] : llvm::zip_equal(types, layout.wordOffsets))
        os << "  {.word = " << word << ", .kind = " << operandKindSpelling(type)
           << ", .flash = " << (memSpaceOf(type) == MemorySpace::flash) << "},\n";
    });
    layouts << "  {.symbol = \"" << symbol << "\", .record_bytes = " << layout.bytes
            << ", .num_operands = " << types.size() << ", .operands = " << symbol
            << "_record_operands},\n";
  }
  if (spec.backend == kLlvmBackend)
    os << "extern const EpicKernelFunc epic_" << spec.kindName()
       << "_kernel_entries[] __attribute__((weak, visibility(\"hidden\")));\n";
  printCArray(os, "static const EpicKernelLayout epic_" + spec.kindName() + "_kernel_layouts",
              kernels.size(), [&] { os << rows; });
}

void printEntryTable(raw_ostream &os, ArrayRef<KernelOp> kernels, const CsdModel &model, ComputeUnit unit) {
  SmallVector<std::string> symbols;
  for (KernelOp kernel : kernels)
    symbols.push_back(kernel_abi::loweredSymbol(kernel));
  StringRef unitKindName = model.unitSpec(unit).kindName();
  os << "\n/* The kernels of unit '" << model.unitName(unit)
     << "' by kernel index. */\n";
  for (const std::string &symbol : symbols)
    os << "void " << symbol << "(intptr_t instance, intptr_t worker, void *args);\n";
  if (unit == model.controlUnit())
    os << "static ";
  printCArray(os, "const EpicKernelFunc epic_" + unitKindName + "_kernel_entries", symbols.size(), [&] {
    for (const auto &symbol : symbols)
      os << "  " << symbol << ",\n";
  });
  if (unit != model.controlUnit())
    os << "const int64_t epic_" << unitKindName << "_kernel_count = " << symbols.size() << ";\n";
}

void printTables(raw_ostream &os, const ProgramLayout &layout, ComputeUnit unit, bool controlOnly) {
  const auto &model = layout.model;
  bool control = unit == model.controlUnit();
  os << (control ? "#include \"epic_rt.h\"\n" : "#include \"epic_kernel_abi.h\"\n");
  if (auto kernels = layout.kernels(unit); !kernels.empty())
    printEntryTable(os, kernels, model, unit);
  if (!control)
    return;

  std::string tables;
  llvm::raw_string_ostream rows(tables);
  for (ComputeUnit target : model.units()) {
    auto kernels = layout.kernels(target);
    if (kernels.empty())
      continue;
    const auto &spec = model.unitSpec(target);
    std::string prefix = ("epic_" + spec.kindName() + "_kernel_").str();
    rows << "    [" << spec.constantName() << "] = {";
    if (target == unit)
      rows << prefix << "entries, NULL";
    else if (controlOnly)
      rows << "NULL, NULL";
    else {
      printKernelLayouts(os, kernels, spec);
      rows << (spec.backend == kLlvmBackend ? prefix + "entries" : "NULL") << ", " << prefix << "layouts";
    }
    rows << ", " << kernels.size() << "},\n";
  }
  printRuntimeDescriptor(os, layout, tables);
}

struct EmitProgramPass : public epic::impl::EmitProgramBase<EmitProgramPass> {
  using EmitProgramBase::EmitProgramBase;

  void runOnOperation() override;
  FailureOr<json::Array> emitTargets(const ProgramLayout &layout);
  FailureOr<std::unique_ptr<llvm::ToolOutputFile>> open(StringRef file) {
    SmallString<128> path(directory.getValue());
    llvm::sys::path::append(path, file);
    return openOutput(getOperation(), path);
  }
};

FailureOr<json::Array> EmitProgramPass::emitTargets(const ProgramLayout &layout) {
  const auto &model = layout.model;
  ProgramOp program = layout.program;
  StringRef name = program.getSymName();
  ComputeUnitList units{model.controlUnit()};
  if (!controlOnly)
    for (ComputeUnit unit : model.units())
      if (unit != model.controlUnit() && !layout.kernels(unit).empty())
        units.push_back(unit);

  json::Array targets;
  for (ComputeUnit unit : units) {
    StringRef unitName = model.unitName(unit);
    json::Object entry{{"unit", unitName}};
    if (model.unitSpec(unit).backend == kLlvmBackend) {
      std::string file = unit == model.controlUnit() ? (name + "_tables.c").str()
                                                    : (name + "_" + unitName + "_kernels.c").str();
      if (llvm::sys::path::filename(file) != file)
        return program.emitError("invalid runtime table filename");
      auto output = open(file);
      if (failed(output))
        return failure();
      printTables((*output)->os(), layout, unit, controlOnly);
      (*output)->keep();
      entry["tables"] = file;
    } else if (model.unitSpec(unit).backend == kOnnxBackend) {
      auto files = emitOnnxGraphs(getOperation(), layout.kernels(unit), directory);
      if (failed(files))
        return failure();
      entry["onnx_files"] = *files;
    } else {
      return program.emitError() << "unit '" << unitName << "' has kernels but no backend";
    }
    targets.push_back(std::move(entry));
  }
  return targets;
}

void EmitProgramPass::runOnOperation() {
  ModuleOp module = getOperation();
  const auto &model = csdModel(&getContext());
  if (model.unitSpec(model.controlUnit()).backend != kLlvmBackend) {
    module.emitError("the control unit requires the LLVM backend");
    return signalPassFailure();
  }
  auto program = singleProgram(module);
  if (failed(program))
    return signalPassFailure();
  if (directory.empty()) {
    module.emitError("epic-emit-program requires an output directory");
    return signalPassFailure();
  }
  if (std::error_code error = llvm::sys::fs::create_directories(directory.getValue())) {
    module.emitError("cannot create output directory '") << directory << "': " << error.message();
    return signalPassFailure();
  }
  StringRef name = program->getSymName();
  auto handler = open((name + "_handler.c").str());
  auto slots = open((name + "_slots.json").str());
  if (failed(handler) || failed(slots))
    return signalPassFailure();
  ProgramLayout layout(*program, model);
  auto record = runtime::emitHostHandler(layout, (*handler)->os());
  if (failed(record))
    return signalPassFailure();
  auto targets = emitTargets(layout);
  if (failed(targets))
    return signalPassFailure();
  (*record)["targets"] = std::move(*targets);
  (*slots)->os() << json::Object{{name, std::move(*record)}} << '\n';
  (*handler)->keep();
  (*slots)->keep();
}

}
