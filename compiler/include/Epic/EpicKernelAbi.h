// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_KERNEL_ABI_H
#define EPIC_KERNEL_ABI_H

#include "Epic/CsdModel.h"
#include "epic_kernel_abi.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <string>

namespace mlir {
namespace epic {

inline constexpr Bytes kAllocAlignment = 64;
inline constexpr Bytes kDataWordBytes = 8;

namespace kernel_abi {

std::string loweredSymbol(StringRef program, StringRef kernel);
std::string loweredSymbol(Operation *symbolOp);

bool usesCInterface(FunctionType signature);

struct RecordLayout {
  explicit RecordLayout(TypeRange types);

  SmallVector<int64_t> wordOffsets;
  Bytes bytes;
};

/// One i64 record word holding the bits of `scalar` zero-extended.
Value encodeScalar(OpBuilder &builder, Location loc, Value scalar);

}
}
}

#endif
