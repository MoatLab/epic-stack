// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_PASSES_H
#define EPIC_PASSES_H

#include "Epic/EpicDialect.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"

namespace mlir {
namespace epic {

enum class SearchStrategy { joint, fuseThenPlace };

#define GEN_PASS_DECL
#include "Epic/Passes.h.inc"

#define GEN_PASS_REGISTRATION
#include "Epic/Passes.h.inc"

void registerPipelines();

void buildCandidatePipeline(OpPassManager &pm);

void writePhases(raw_ostream &os);

LogicalResult prepareLoopCarriedTensors(Operation *root);
}
}

#endif
