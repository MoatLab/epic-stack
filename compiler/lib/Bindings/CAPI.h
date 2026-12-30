// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_BINDINGS_CAPI_H
#define EPIC_BINDINGS_CAPI_H

#include "mlir-c/IR.h"

#ifdef __cplusplus
extern "C" {
#endif

MLIR_DECLARE_CAPI_DIALECT_REGISTRATION(Epic, epic);

MLIR_CAPI_EXPORTED void epicRegisterValueBoundsModels(MlirDialectRegistry registry);

/// Appends the body block of the `epic.stream` op `stream` with the arguments
/// its operands give it; returns the tile argument and sets `firstCarry` to
/// the position of the first carry argument.
MLIR_CAPI_EXPORTED MlirValue epicStreamAddBody(MlirOperation stream, intptr_t *firstCarry);

#ifdef __cplusplus
}
#endif

#endif
