// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_EPICDIALECT_H
#define EPIC_EPICDIALECT_H

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/StringRef.h"

#include <memory>

namespace mlir {
namespace epic {
class CsdModel;
struct Profile;
}
}

#include "Epic/EpicDialect.h.inc"

#define GET_TYPEDEF_CLASSES
#include "Epic/EpicTypes.h.inc"

namespace mlir {
namespace epic {

namespace annot {
inline constexpr StringLiteral kNode = "epic.node";
inline constexpr StringLiteral kRuntimeEstimate = "epic.runtime_estimate";
inline constexpr StringLiteral kCapacity = "epic.capacity";
inline constexpr StringLiteral kCsdModel = "epic.csd_model";
inline constexpr StringLiteral kParam = "epic.param";
inline constexpr StringLiteral kReadAsIndex = "epic.read_as_index";
inline constexpr StringLiteral kMutable = "epic.mutable";
inline constexpr StringLiteral kUnsigned = "epic.unsigned";
inline constexpr StringLiteral kMutArg = "epic.mut_arg";
inline constexpr StringLiteral kResultIsHandle = "epic.result_is_handle";
inline constexpr StringLiteral kDimExpr = "epic.dim_expr";
inline constexpr StringLiteral kDenseOps = "epic.dense_ops";
}

void copyEpicAttributes(Operation *from, Operation *to);

const CsdModel &csdModel(MLIRContext *ctx);
const Profile &lookupProfile(MLIRContext *ctx);

/// Call ahead of upstream's registrations: an op keeps the first model of an
/// interface attached to it.
void registerValueBoundsModels(DialectRegistry &registry);

}
}

#endif
