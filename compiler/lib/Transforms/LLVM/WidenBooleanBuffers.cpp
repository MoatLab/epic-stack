// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "Epic/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/AttrTypeSubElements.h"
#include "mlir/IR/Builders.h"

namespace mlir::epic {
#define GEN_PASS_DEF_WIDENBOOLEANBUFFERS
#include "Epic/Passes.h.inc"
}

using namespace mlir;
using namespace mlir::epic;

namespace {

struct WidenBooleanBuffersPass : public epic::impl::WidenBooleanBuffersBase<WidenBooleanBuffersPass> {
  void runOnOperation() override {
    OpBuilder builder(&getContext());
    Type i8 = builder.getI8Type();
    getOperation().walk([&](Operation *op) {
      if (auto load = dyn_cast<memref::LoadOp>(op); load && load.getType().isInteger(1)) {
        Value byte = load.getResult();
        byte.setType(i8);
        builder.setInsertionPointAfter(load);
        Value zero = arith::ConstantIntOp::create(builder, load.getLoc(), 0, 8);
        auto bit = arith::CmpIOp::create(builder, load.getLoc(), arith::CmpIPredicate::ne, byte, zero);
        byte.replaceAllUsesExcept(bit, bit);
      } else if (auto store = dyn_cast<memref::StoreOp>(op); store && store.getValue().getType().isInteger(1)) {
        builder.setInsertionPoint(store);
        store.getValueMutable().assign(arith::ExtUIOp::create(builder, store.getLoc(), i8, store.getValue()));
      } else if (auto global = dyn_cast<memref::GlobalOp>(op)) {
        auto initial = dyn_cast_or_null<DenseIntElementsAttr>(global.getInitialValueAttr());
        if (initial && initial.getElementType().isInteger(1))
          global.setInitialValueAttr(initial.mapValues(i8, [](const APInt &bit) { return bit.zext(8); }));
      }
    });

    AttrTypeReplacer replacer;
    replacer.addReplacement([&](MemRefType type) -> std::optional<Type> {
      if (!type.getElementType().isInteger(1))
        return std::nullopt;
      return MemRefType::Builder(type).setElementType(i8);
    });
    replacer.recursivelyReplaceElementsIn(getOperation(), true, false, true);
  }
};

}
