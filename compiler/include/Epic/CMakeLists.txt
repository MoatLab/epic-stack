# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

set(LLVM_TARGET_DEFINITIONS EpicInterfaces.td)
mlir_tablegen(EpicInterfaces.h.inc -gen-op-interface-decls)
mlir_tablegen(EpicInterfaces.cpp.inc -gen-op-interface-defs)

set(LLVM_TARGET_DEFINITIONS EpicOps.td)
mlir_tablegen(EpicOps.h.inc -gen-op-decls)
mlir_tablegen(EpicOps.cpp.inc -gen-op-defs)

set(LLVM_TARGET_DEFINITIONS EpicDialect.td)
mlir_tablegen(EpicDialect.h.inc -gen-dialect-decls -dialect=epic)
mlir_tablegen(EpicDialect.cpp.inc -gen-dialect-defs -dialect=epic)
mlir_tablegen(EpicTypes.h.inc -gen-typedef-decls -typedefs-dialect=epic)
mlir_tablegen(EpicTypes.cpp.inc -gen-typedef-defs -typedefs-dialect=epic)
mlir_tablegen(EpicEnums.h.inc -gen-enum-decls)
mlir_tablegen(EpicEnums.cpp.inc -gen-enum-defs)
mlir_tablegen(EpicAttrs.h.inc -gen-attrdef-decls -attrdefs-dialect=epic)
mlir_tablegen(EpicAttrs.cpp.inc -gen-attrdef-defs -attrdefs-dialect=epic)

add_public_tablegen_target(EpicOpsIncGen)

set(LLVM_TARGET_DEFINITIONS Passes.td)
mlir_tablegen(Passes.h.inc -gen-pass-decls -name EpicTransforms)
add_public_tablegen_target(EpicTransformsPassIncGen)
