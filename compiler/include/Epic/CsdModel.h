// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_CSDMODEL_H
#define EPIC_CSDMODEL_H

#include "mlir/IR/Diagnostics.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/ErrorHandling.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace mlir {
namespace epic {

class ComputeUnit {
public:
  ComputeUnit() = default;
  explicit ComputeUnit(unsigned pos) : pos(pos) {}
  unsigned index() const { return pos; }
  bool operator==(ComputeUnit other) const { return pos == other.pos; }
  bool operator!=(ComputeUnit other) const { return pos != other.pos; }
  bool operator<(ComputeUnit other) const { return pos < other.pos; }

private:
  unsigned pos = 0;
};

using ComputeUnitList = SmallVector<ComputeUnit, 3>;

using EstimatedSeconds = double;
using Bytes = int64_t;

struct FlashPath {
  std::string name;
  std::optional<int64_t> directBuffers;

  bool isDirect() const { return directBuffers.has_value(); }
};

struct SystolicArray {
  int64_t edge = 0;
  int64_t count = 0;
};

struct LlvmTarget {
  std::string triple;
  std::string features;
  std::string abi;
  std::string isa;
  int64_t minVectorBits = 0;
};

struct LocalMemory {
  Bytes capacity = 0;
  double bandwidth = 0;
  EstimatedSeconds dmaOverhead = 0;
};

struct CoreTiming {
  Bytes registerBytes = 0;
  EstimatedSeconds loadByte = 0;
  EstimatedSeconds instruction = 0;
  EstimatedSeconds flashCall = 0;
  EstimatedSeconds dmaCall = 0;
};

struct Flash {
  Bytes pageBytes = 0;
  int32_t channels = 0, diesPerChannel = 0;
  double bandwidthPerChannel = 0;
  EstimatedSeconds readLatency = 0, commandOverhead = 0;
  int32_t ftlQueueDepth = 0;
  EstimatedSeconds ftlReadOverhead = 0;

  int64_t pagesOf(Bytes bytes) const { return llvm::divideCeil(bytes, pageBytes); }

  int64_t numDies() const { return int64_t(channels) * diesPerChannel; }
  int64_t ftlPrefetchDepth(int64_t pagesPerRead = 1) const {
    return std::min<int64_t>(ftlQueueDepth, llvm::divideCeil(numDies(), pagesPerRead));
  }
};

inline constexpr StringLiteral kLlvmBackend = "llvm";
inline constexpr StringLiteral kOnnxBackend = "onnx";

struct ComputeUnitSpec {
  std::string name;
  bool control = false;
  bool kernelCopiesBuffers = true;
  double denseThroughput = 0.0;
  std::optional<double> vectorThroughput;
  std::optional<SystolicArray> systolicArray;
  std::vector<std::string> elemTypes;
  FlashPath flashPath;
  std::optional<std::string> backend;
  std::optional<LlvmTarget> llvmTarget;
  enum class Kind {
#define EPIC_RT_UNIT(CONSTANT, kind, number) kind = number,
#include "epic_rt_abi.def"
  };
  Kind kind = Kind::arm;
  StringRef kindName() const {
    switch (kind) {
#define EPIC_RT_UNIT(CONSTANT, known, number)                                \
  case Kind::known:                                                            \
    return #known;
#include "epic_rt_abi.def"
    }
    llvm_unreachable("a kind outside epic_rt_abi.def");
  }
  StringRef constantName() const {
    switch (kind) {
#define EPIC_RT_UNIT(CONSTANT, known, number)                                  \
  case Kind::known:                                                            \
    return "EPIC_UNIT_" #CONSTANT;
#include "epic_rt_abi.def"
    }
    llvm_unreachable("a kind outside epic_rt_abi.def");
  }

  int32_t numCores = 0;
  EstimatedSeconds launchOverhead = 0;
  std::optional<LocalMemory> local;
  std::optional<CoreTiming> core;

  bool supports(StringRef elemType) const { return llvm::is_contained(elemTypes, elemType); }
  bool isDisabled() const { return numCores == 0; }
};

class CsdModel {
public:
  static FailureOr<CsdModel> loadFile(StringRef path, function_ref<InFlightDiagnostic()> emitError);

  StringRef getName() const { return name; }

  const ComputeUnitSpec &unitSpec(ComputeUnit unit) const { return specs[unit.index()]; }
  unsigned numUnits() const { return specs.size(); }
  auto units() const {
    return llvm::map_range(llvm::seq(numUnits()), [](unsigned i) { return ComputeUnit(i); });
  }
  const ComputeUnitList &enabledUnits() const { return enabled; }
  ComputeUnit controlUnit() const { return control; }
  StringRef unitName(ComputeUnit unit) const { return unitSpec(unit).name; }
  void writeResources(raw_ostream &os) const;

  const Flash &flash() const { return storage; }
  Bytes slmCapacity() const { return slmBytes; }
  double slmBandwidth() const { return slmRate; }
  double linkBandwidth() const { return linkRate; }
  std::optional<ComputeUnit> findUnit(StringRef name) const {
    for (ComputeUnit unit : units())
      if (unitName(unit) == name)
        return unit;
    return std::nullopt;
  }
  ComputeUnit unitNamed(StringRef name) const { return *findUnit(name); }
  std::optional<ComputeUnit> enabledUnitOfKind(ComputeUnitSpec::Kind kind) const {
    for (ComputeUnit unit : enabledUnits())
      if (unitSpec(unit).kind == kind)
        return unit;
    return std::nullopt;
  }
  bool kernelCopiesBuffers(ComputeUnit unit) const { return unitSpec(unit).kernelCopiesBuffers; }
  bool hasLocalMem(ComputeUnit unit) const { return unitSpec(unit).local.has_value(); }
  bool kernelComputesInLocalMem(std::optional<ComputeUnit> unit) const {
    return unit && kernelCopiesBuffers(*unit) && hasLocalMem(*unit);
  }
  int64_t numCores(ComputeUnit unit) const { return unitSpec(unit).numCores; }
  double denseThroughput(ComputeUnit unit) const { return unitSpec(unit).denseThroughput; }
  double vectorThroughput(ComputeUnit unit) const {
    const ComputeUnitSpec &spec = unitSpec(unit);
    return spec.vectorThroughput.value_or(spec.denseThroughput);
  }

  const FlashPath &flashPath(std::optional<ComputeUnit> unit) const {
    return unit ? unitSpec(*unit).flashPath : taskPath;
  }
  std::optional<ComputeUnit> kernelFlashReader() const {
    for (ComputeUnit unit : enabledUnits())
      if (flashPath(unit).isDirect())
        return unit;
    return std::nullopt;
  }

  bool workersUseSlm(ComputeUnit unit) const { return !flashPath(unit).isDirect() || !hasLocalMem(unit); }

private:
  Flash storage;
  Bytes slmBytes = 0;
  double slmRate = 0, linkRate = 0;
  std::string name;
  std::vector<ComputeUnitSpec> specs;
  FlashPath taskPath;
  ComputeUnitList enabled;
  ComputeUnit control;
};

}
}

#endif
