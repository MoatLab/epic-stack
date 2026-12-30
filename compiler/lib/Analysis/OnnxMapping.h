// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_LIB_ANALYSIS_ONNXMAPPING_H
#define EPIC_LIB_ANALYSIS_ONNXMAPPING_H

#include "Epic/EpicOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Operation.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <variant>

namespace mlir {
namespace epic {

inline constexpr int64_t kOnnxOpset = 17;

int onnxElemType(Type elem);

struct OnnxAccumulation {
  StringRef node;
  arith::AtomicRMWKind combineKind;
  Value incoming;
  SmallVector<int64_t, 4> convPads;
};

using OnnxPayload = SmallVector<StringRef, 4>;
using OnnxReshape = ArrayRef<int64_t>;

std::string onnxRejectionReason(Operation *op);

// A kernel mapping is valid only while the source IR is unchanged.
struct OnnxStep {
  Operation *op;
  std::variant<GatherOp, tensor::PadOp, OnnxReshape, OnnxPayload, TypedAttr, OnnxAccumulation> form;
  SmallVector<Value, 2> inputs;
};

struct OnnxKernelMapping {
  KernelOp kernel;
  SmallVector<Value> inputs;
  SmallVector<OnnxStep, 4> steps;
  DenseMap<std::pair<Value, int64_t>, unsigned> dimArgs;
};

FailureOr<OnnxKernelMapping> mapOnnxKernel(KernelOp kernel);
SmallVector<Value> onnxIntermediates(KernelOp kernel);

}
}

#endif
