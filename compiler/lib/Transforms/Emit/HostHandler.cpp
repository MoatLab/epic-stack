// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "Emit.h"

#include "Epic/EpicAttrs.h"
#include "Epic/EpicOps.h"
#include "Epic/CsdModel.h"

#include "epic_cmdset.h"

#include "mlir/Support/DebugStringHelper.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;
using namespace mlir::epic;
namespace json = llvm::json;

namespace {

enum class Binding { submit, finish, prepare, fields };

struct CParam {
  StringRef role;
  StringRef ctype;
  StringRef suffix = "";
  int64_t count = 0;

  void declare(raw_ostream &os, SlotOp slot) const {
    os << ctype << (ctype.ends_with("*") ? "" : " ") << slot.getSymName() << suffix;
    if (count)
      os << "[" << count << "]";
  }
};

std::string slotSymbol(SlotOp slot, StringRef suffix) { return (slot.getSymName() + suffix).str(); }

std::string byteCountOf(SlotOp slot) {
  if (std::optional<Bytes> bytes = slot.getBytesIfStatic())
    return std::to_string(*bytes);
  return slotSymbol(slot, "_bytes");
}

std::string paramValue(SlotOp slot) {
  return (slot.isHostBuffer() ? "call->" : "") + slotSymbol(slot, "_key");
}

StringRef scalarCType(SlotOp slot) {
  Type type = slot.getType().getElementType();
  if (isa<IndexType>(type))
    return "int64_t";
  if (type.isF32())
    return "float";
  if (type.isF64())
    return "double";
  switch (type.getIntOrFloatBitWidth()) {
  case 1:
    return "bool";
  case 8:
    return slot.getUnsigned_() ? "uint8_t" : "int8_t";
  case 16:
    return slot.getUnsigned_() || isa<FloatType>(type) ? "uint16_t" : "int16_t";
  case 32:
    return slot.getUnsigned_() ? "uint32_t" : "int32_t";
  default:
    return slot.getUnsigned_() ? "uint64_t" : "int64_t";
  }
}

class HandlerEmitter {
public:
  explicit HandlerEmitter(const runtime::ProgramLayout &layout) : layout(layout) {}

  LogicalResult collectBindings();

  void printHandler(raw_ostream &os) const;
  json::Object slotRecord(SlotOp slot) const;

private:
  auto slotsWith(SlotRole role) const {
    return llvm::make_filter_range(layout.slots, [role](SlotOp slot) { return slot.getRole() == role; });
  }
  SmallVector<CParam, 2> params(SlotOp slot, Binding binding) const;
  void printParams(raw_ostream &os, Binding binding) const;
  void printCallType(raw_ostream &os) const;
  void printSubmit(raw_ostream &os) const;
  void printFinish(raw_ostream &os) const;
  void printArgsType(raw_ostream &os) const;
  void printPrepare(raw_ostream &os) const;
  void printRun(raw_ostream &os) const;
  std::string callType() const { return ("EpicCsdCall_" + name).str(); }
  std::string argsType() const { return ("EpicCsdArgs_" + name).str(); }
  StringRef name;
  const runtime::ProgramLayout &layout;
  DenseMap<SlotOp, SmallVector<SlotOp>> resultDims;
  llvm::MapVector<SlotOp, llvm::SmallSetVector<SlotOp, 2>> sizeSources;
};

SmallVector<CParam, 2> HandlerEmitter::params(SlotOp slot, Binding binding) const {
  if (binding == Binding::prepare) {
    if (slot.isResult() || (slot.isDataWord() && sizeSources.contains(slot)))
      return {};
    if (slot.getMemorySpace() == MemorySpace::flash)
      return {{"file", "EpicCsdFile"}};
  }

  CParam bytes{"bytes", "int64_t", "_bytes"};
  SmallVector<CParam, 2> result;
  if (slot.getRole() == SlotRole::host_result) {
    if (binding == Binding::finish)
      return {{"buffer", "void *"}, bytes};
    if (binding == Binding::fields)
      result.push_back(bytes);
  } else if (binding != Binding::finish) {
    if (slot.isDataWord())
      return {{"scalar", scalarCType(slot)}};
    if (slot.getRole() == SlotRole::host_input)
      return {{"buffer", "const void *"}, bytes};
    result.push_back({"key", "uint64_t", "_key"});
  }
  if (binding == Binding::fields && slot.isResult() && slot.getType().getRank())
    result.push_back({"shape", "int64_t", "_shape", slot.getType().getRank()});
  return result;
}

LogicalResult HandlerEmitter::collectBindings() {
  ProgramOp program = layout.program;
  name = program.getSymName();
  if (Bytes bytes = layout.bufferBytes(); bytes > EPIC_CSD_MIN_TRANSFER)
    return program.emitError("a call passes ")
           << bytes / kDataWordBytes << " words of params[] and data in the Execute command's buffer, "
           << bytes << " bytes, and the buffer holds at most " << EPIC_CSD_MIN_TRANSFER << " on every device";
  for (SlotOp slot : layout.slots) {
    auto dims = bindingDimSources(slot);
    if (failed(dims))
      return failure();
    // prepare infers a scalar from whole rows even when submit takes it explicitly.
    if ((slot.getRole() == SlotRole::host_input || slot.getMemorySpace() == MemorySpace::flash) && dims->size() == 1) {
      if (!slot.getUnitBytes())
        return slot.emitOpError("cannot infer a dimension from zero-byte rows");
      sizeSources[dims->front()].insert(slot);
    }
    if (slot.isResult()) {
      for (SlotOp src : *dims)
        if (src && !src.isDataWord())
          sizeSources[src].insert(src);
      resultDims.try_emplace(slot, std::move(*dims));
    }
  }
  return success();
}

void HandlerEmitter::printParams(raw_ostream &os, Binding binding) const {
  for (SlotOp slot : layout.slots) {
    auto slotParams = params(slot, binding);
    if (slotParams.empty())
      continue;
    os << ",\n    /* " << (slot.isResult() ? "result " : "argument ")
       << *slot.getIndex() << ", " << slot.getType();
    if (StringAttr param = slot.getParamAttr())
      os << ", '" << param.getValue() << "'";
    os << " */\n    ";
    llvm::interleaveComma(slotParams, os, [&](const CParam &param) { param.declare(os, slot); });
  }
}

void HandlerEmitter::printCallType(raw_ostream &os) const {
  os << "typedef struct {\n  EpicCsdCompletion done;\n";
  for (SlotOp slot : layout.slots)
    if (slot.isHostBuffer())
      os << "  uint64_t " << slotSymbol(slot, "_key") << ";\n";
  if (auto bytes = layout.bufferBytes())
    os << "  _Alignas(SECTOR_SIZE) uint64_t buffer[" << bytes / kDataWordBytes << "];\n";
  os << "} " << callType() << ";\n\n"
     << callType() << " *epic_csd_new_call_" << name << "(void) {\n"
     << "  return aligned_alloc(_Alignof(" << callType() << "), sizeof(" << callType() << "));\n}\n\n";
}

std::string sourceBytes(SlotOp src) {
  return slotSymbol(src, src.getMemorySpace() == MemorySpace::flash ? ".bytes" : "_bytes");
}

std::string dimSizeValue(SlotOp src) {
  if (!src)
    return "-1";
  if (src.isDataWord())
    return src.getSymName().str();
  std::string rows = sourceBytes(src);
  if (src.getUnitBytes() > 1)
    rows += " / " + std::to_string(src.getUnitBytes());
  return src.getMemorySpace() == MemorySpace::flash ? "(int64_t)(" + rows + ")" : rows;
}

void printResultBytes(raw_ostream &os, SlotOp slot, ArrayRef<SlotOp> dims) {
  std::string bytes = slotSymbol(slot, "_bytes");
  os << "  int64_t " << bytes << " = " << slot.getUnitBytes() << ";\n";
  for (SlotOp dim : dims) {
    std::string extent = dimSizeValue(dim);
    os << "  if (" << extent << " < 0 || __builtin_mul_overflow(" << bytes << ", " << extent
       << ", &" << bytes << "))\n    return -1;\n";
  }
}

void HandlerEmitter::printSubmit(raw_ostream &os) const {
  auto hostInputs = slotsWith(SlotRole::host_input);
  os << "int epic_csd_submit_" << name
     << "(\n    int nvme_fd, uint16_t pind,\n    " << callType() << " *call";
  printParams(os, Binding::submit);
  os << ") {\n";
  for (SlotOp slot : hostInputs) {
    StringRef symbol = slot.getSymName();
    os << "  if (" << symbol << "_bytes < " << slot.getBytesIfStatic().value_or(0)
       << " || (!" << symbol << " && " << symbol << "_bytes))\n    return -1;\n";
  }
  for (SlotOp slot : layout.slots) {
    if (!slot.isResult() || slot.getBytesIfStatic())
      continue;
    const auto &dims = resultDims.at(slot);
    if (llvm::all_of(dims, [](SlotOp src) { return src && src.isDataWord(); }))
      printResultBytes(os, slot, dims);
  }
  int64_t numParams = layout.numParams;
  if (numParams)
    os << "  uint64_t params[" << numParams << "];\n";
  if (layout.numDataWords) {
    os << "  uint64_t data[" << layout.numDataWords << "] = {0};\n";
    for (SlotOp slot : layout.data())
      os << "  memcpy(&data[" << layout.position.at(slot) << "], &" << slot.getSymName() << ", "
         << *slot.getBytesIfStatic() << ");\n";
  }
  std::string onFailure = "return -1;";
  for (SlotOp slot : layout.params()) {
    std::string key = paramValue(slot);
    if (slot.isHostBuffer())
      os << "  " << key << " = epic_csd_new_key();\n";
    if (slot.getRole() == SlotRole::host_input) {
      os << "  if (epic_csd_write(nvme_fd, " << key << ", " << slot.getSymName() << ", "
         << byteCountOf(slot) << ") < 0)\n    " << onFailure << "\n";
      onFailure = "goto release_" + slot.getSymName().str() + ";";
    }
    os << "  params[" << layout.position.at(slot) << "] = " << key << ";\n";
  }
  os << (hostInputs.empty() ? "  return " : "  if (")
     << "epic_csd_submit_exec(nvme_fd, pind, &call->done, " << (numParams ? "params" : "NULL")
     << ", " << numParams << ", " << (layout.numDataWords ? "data" : "NULL")
     << ", " << layout.dataBytes() << ", " << (layout.bufferBytes() ? "call->buffer" : "NULL") << ")";
  if (hostInputs.empty()) {
    os << ";\n}\n\n";
    return;
  }
  os << " == 0)\n    return 0;\n";
  for (auto [index, input] : llvm::enumerate(llvm::reverse(hostInputs))) {
    SlotOp slot = input;
    if (index)
      os << "release_" << slot.getSymName() << ":\n";
    os << "  epic_csd_release(nvme_fd, " << paramValue(slot) << ");\n";
  }
  os << "  return -1;\n}\n\n";
}

void HandlerEmitter::printFinish(raw_ostream &os) const {
  auto hostInputs = slotsWith(SlotRole::host_input);
  auto hostOutputs = slotsWith(SlotRole::host_result);
  os << "int epic_csd_finish_" << name << "(\n    int nvme_fd, " << callType() << " *call";
  printParams(os, Binding::finish);
  if (hostInputs.empty() && hostOutputs.empty()) {
    os << ") {\n  (void)nvme_fd;\n  return epic_csd_wait(&call->done);\n}\n\n";
    return;
  }
  os << ") {\n  int status = epic_csd_wait(&call->done);\n";
  if (!hostInputs.empty()) {
    os << "  if (!epic_csd_accepted(&call->done)) {\n";
    for (SlotOp slot : llvm::reverse(hostInputs))
      os << "    epic_csd_release(nvme_fd, " << paramValue(slot) << ");\n";
    os << "  }\n";
  }
  if (!hostOutputs.empty())
    os << "  if (status)\n    return status;\n";
  for (SlotOp slot : hostOutputs) {
    std::string bytes = slotSymbol(slot, "_bytes");
    std::string read = slotSymbol(slot, "_read");
    os << "  int64_t " << read << " = ";
    os << "status || " << bytes << " < " << slot.getBytesIfStatic().value_or(0)
       << " || (!" << slot.getSymName() << " && " << bytes << ") ? -1 : ";
    os << "epic_csd_read(nvme_fd, " << paramValue(slot) << ", " << slot.getSymName() << ", (uint64_t)"
       << bytes << ");\n  if (" << read << " < 0 || " << read << " > " << bytes << ") {\n"
       << "    epic_csd_release(nvme_fd, " << paramValue(slot) << ");\n    status = -1;\n  }\n";
  }
  os << "  return status;\n}\n\n";
}

void HandlerEmitter::printHandler(raw_ostream &os) const {
  os << "\n/* Program @" << name << ". */\n";
  printCallType(os);
  printSubmit(os);
  printFinish(os);
  printArgsType(os);
  printPrepare(os);
  printRun(os);
}

void printRejection(raw_ostream &os, const Twine &condition, const Twine &msg,
                    StringRef bytes) {
  os << "  if (" << condition << ") {\n    fprintf(stderr, \"" << msg
     << "\\n\", (long)" << bytes << ");\n    return -1;\n  }\n";
}

std::string argumentNoun(StringRef program, SlotOp slot) {
  return (program + ": argument " + Twine(*slot.getIndex())).str();
}

void HandlerEmitter::printArgsType(raw_ostream &os) const {
  os << "typedef struct {\n";
  if (layout.slots.empty())
    os << "  bool unused;\n";
  for (SlotOp slot : layout.slots)
    for (const CParam &field : params(slot, Binding::fields)) {
      os << "  ";
      field.declare(os, slot);
      os << ";\n";
    }
  os << "} " << argsType() << ";\n\n";
}

void printLengthCheck(raw_ostream &os, StringRef program, SlotOp src) {
  std::string var = sourceBytes(src);
  std::string noun = argumentNoun(program, src);
  if (src.getMemorySpace() == MemorySpace::flash) {
    printRejection(os, var + " > INT64_MAX", noun + " exceeds the maximum byte count (%ld)", "INT64_MAX");
  } else if (src.isPersistent()) {
    os << "  int64_t " << var << " = epic_csd_read(nvme_fd, " << paramValue(src) << ", NULL, 0);\n";
    printRejection(os, var + " < 0", noun + " names no ready object; reading its size gave %ld", var);
  } else {
    printRejection(os, var + " < 0", noun + " has a negative byte count (%ld)", var);
  }
  if (src.getUnitBytes() > 1) {
    std::string unit = std::to_string(src.getUnitBytes());
    printRejection(os, var + " % " + unit + " != 0", noun + " holds %ld bytes, not a multiple of " + unit, var);
  }
}

void HandlerEmitter::printPrepare(raw_ostream &os) const {
  os << "int epic_csd_prepare_" << name << "(\n    int nvme_fd, " << argsType() << " *args";
  printParams(os, Binding::prepare);
  os << ") {\n  (void)nvme_fd;\n  *args = (" << argsType() << "){0};\n";
  for (SlotOp slot : slotsWith(SlotRole::object_input)) {
    if (slot.getMemorySpace() != MemorySpace::flash)
      continue;
    StringRef file = slot.getSymName();
    os << "  if (" << file << ".path)\n    " << file << ".key = epic_csd_bind_file(nvme_fd, "
       << file << ".path, &" << file << ".bytes);\n"
       << "  if (!" << file << ".key)\n    return -1;\n"
       << "  uint64_t " << paramValue(slot) << " = " << file << ".key;\n";
  }
  for (auto &[dim, sources] : sizeSources) {
    SlotOp first = sources.front();
    bool inferScalar = SlotOp(dim).isDataWord();
    std::string extent = dimSizeValue(inferScalar ? dim : first);
    for (SlotOp src : sources) {
      printLengthCheck(os, name, src);
      if (src != first)
        printRejection(os, dimSizeValue(src) + " != " + extent,
                       argumentNoun(name, src) + " has %ld rows, inconsistent with argument " +
                           Twine(*first.getIndex()), dimSizeValue(src));
      else if (inferScalar)
        os << "  int64_t " << extent << " = " << dimSizeValue(src) << ";\n";
    }
  }
  for (SlotOp slot : layout.slots) {
    StringRef symbol = slot.getSymName();
    if (slot.isArgument()) {
      for (const CParam &param : params(slot, Binding::submit))
        os << "  args->" << symbol << param.suffix << " = " << symbol << param.suffix << ";\n";
      continue;
    }
    const auto &dims = resultDims.at(slot);
    if (slot.isHostBuffer()) {
      if (!dims.empty())
        printResultBytes(os, slot, dims);
      os << "  args->" << symbol << "_bytes = " << byteCountOf(slot) << ";\n";
    }
    auto next = dims.begin();
    for (auto [dim, size] : llvm::enumerate(slot.getType().getShape())) {
      std::string extent = ShapedType::isDynamic(size) ? dimSizeValue(*next++) : std::to_string(size);
      os << "  args->" << symbol << "_shape[" << dim << "] = " << extent << ";\n";
    }
  }
  os << "  return 0;\n}\n\n";
}

void HandlerEmitter::printRun(raw_ostream &os) const {
  auto retained = slotsWith(SlotRole::object_result);
  auto hostOutputs = slotsWith(SlotRole::host_result);
  os << "int epic_csd_start_" << name << "(\n    int nvme_fd, uint16_t pind, " << callType()
     << " *call, " << argsType() << " *args) {\n";
  if (layout.slots.empty())
    os << "  (void)args;\n";
  for (SlotOp slot : retained)
    os << "  args->" << paramValue(slot) << " = epic_csd_new_key();\n";
  os << "  return epic_csd_submit_" << name << "(nvme_fd, pind, call";
  for (SlotOp slot : layout.slots)
    for (const CParam &param : params(slot, Binding::submit))
      os << ", args->" << slot.getSymName() << param.suffix;
  os << ");\n}\n\n";
  os << "int epic_csd_run_" << name << "(\n    int nvme_fd, uint16_t pind, " << argsType() << " *args";
  printParams(os, Binding::finish);
  os << ") {\n  " << callType() << " call;\n";
  for (SlotOp slot : hostOutputs) {
    StringRef out = slot.getSymName();
    os << "  if (" << out << "_bytes < args->" << out << "_bytes || (!" << out << " && args->"
       << out << "_bytes))\n    return -1;\n";
  }
  os << "  int status = epic_csd_start_" << name << "(nvme_fd, pind, &call, args);\n"
        "  if (status)\n    return status;\n  ";
  os << (retained.empty() ? "return " : "status = ") << "epic_csd_finish_" << name << "(nvme_fd, &call";
  for (SlotOp slot : hostOutputs)
    os << ", " << slot.getSymName() << ", args->" << slot.getSymName() << "_bytes";
  os << ");\n";
  if (!retained.empty()) {
    os << "  if (status && epic_csd_accepted(&call.done)) {\n";
    for (SlotOp slot : retained)
      os << "    epic_csd_release(nvme_fd, args->" << paramValue(slot) << ");\n";
    os << "  }\n  return status;\n";
  }
  os << "}\n";
}

json::Object HandlerEmitter::slotRecord(SlotOp slot) const {
  Type element = slot.getType().getElementType();
  if (slot.getUnsigned_())
    element = IntegerType::get(element.getContext(), element.getIntOrFloatBitWidth(), IntegerType::Unsigned);
  json::Array fields;
  for (const CParam &field : params(slot, Binding::fields))
    fields.push_back(json::Array{slotSymbol(slot, field.suffix), field.ctype, field.count});
  auto bindings = [&](Binding binding) {
    json::Array pairs;
    for (const CParam &param : params(slot, binding))
      pairs.push_back(json::Array{param.role, param.ctype});
    return pairs;
  };
  json::Object record{{"slot", slot.getSymName()}, {"index", *slot.getIndex()}, {"param", slot.getParam()},
                      {"location", nullptr}, {"element_type", debugString(element)},
                      {"bytes", slot.getBytesIfStatic()}, {"unit_bytes", slot.getUnitBytes()},
                      {"persistent", slot.isPersistent()}, {"fields", std::move(fields)},
                      {"submit", bindings(Binding::submit)}, {"finish", bindings(Binding::finish)},
                      {"prepare", bindings(Binding::prepare)}};
  if (slot.isArgument())
    record["location"] = slot.isHostBuffer() ? "host" : slot.getMemorySpace().spelling();
  if (slot.getRole() == SlotRole::object_input && slot.getMemorySpace() != MemorySpace::flash)
    record["upload_space"] = runtime::paramSpace(slot, layout.model);
  return record;
}

}

FailureOr<json::Object> mlir::epic::runtime::emitHostHandler(const ProgramLayout &layout, raw_ostream &os) {
  HandlerEmitter emitter(layout);
  if (failed(emitter.collectBindings()))
    return failure();
  os << "#include <stdint.h>\n"
        "#include <stdio.h>\n"
        "#include <stdlib.h>\n"
        "#include <string.h>\n\n"
        "#include \"epic_cmdset.h\"\n"
        "#include \"epic_csd.h\"\n\n"
        "_Static_assert(EXEC_CMD_PARAM_BYTES == "
     << EXEC_CMD_PARAM_BYTES
     << ",\n               \"the compiler that emitted this file read "
        "another epic_cmdset.h\");\n";
  emitter.printHandler(os);
  json::Array arguments, results;
  for (SlotOp slot : layout.slots)
    (slot.isArgument() ? arguments : results).push_back(emitter.slotRecord(slot));
  return json::Object{{"arguments", std::move(arguments)}, {"results", std::move(results)}};
}
