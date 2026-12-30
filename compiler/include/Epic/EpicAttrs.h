// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_EPICATTRS_H
#define EPIC_EPICATTRS_H

#include "mlir/Dialect/SCF/IR/DeviceMappingInterface.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/DialectImplementation.h"

#include "Epic/EpicEnums.h.inc"

namespace mlir {
namespace epic {

class MemorySpace {
public:
  static constexpr StringLiteral kLocalSuffix = "_local";
  static const MemorySpace slm, flash;

  constexpr MemorySpace() = default;
  static MemorySpace local(MLIRContext *ctx, StringRef unit) {
    return MemorySpace(StringAttr::get(ctx, unit + kLocalSuffix).getValue());
  }

  StringRef spelling() const { return name; }
  bool isLocal() const { return name.ends_with(kLocalSuffix); }
  StringRef unit() const { return isLocal() ? name.drop_back(kLocalSuffix.size()) : StringRef{}; }
  bool operator==(MemorySpace other) const { return name == other.name; }
  bool operator!=(MemorySpace other) const { return !(*this == other); }

private:
  explicit constexpr MemorySpace(StringRef name) : name(name) {}
  StringRef name = "slm";
};

inline constexpr MemorySpace MemorySpace::slm{};
inline constexpr MemorySpace MemorySpace::flash{"flash"};

inline llvm::hash_code hash_value(MemorySpace space) { return llvm::hash_value(space.spelling()); }

}
}

namespace llvm {
template <> struct DenseMapInfo<mlir::epic::MemorySpace> {
  using Space = mlir::epic::MemorySpace;
  static unsigned getHashValue(Space space) { return hash_value(space); }
  static bool isEqual(Space a, Space b) { return a == b; }
};
}

#define GET_ATTRDEF_CLASSES
#include "Epic/EpicAttrs.h.inc"

#endif
