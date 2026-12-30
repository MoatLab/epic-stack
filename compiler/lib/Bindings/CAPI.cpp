// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "Bindings/CAPI.h"

#include "Epic/EpicDialect.h"
#include "Epic/EpicOps.h"
#include "mlir/CAPI/IR.h"
#include "mlir/CAPI/Registration.h"

MLIR_DEFINE_CAPI_DIALECT_REGISTRATION(Epic, epic, mlir::epic::EpicDialect)

void epicRegisterValueBoundsModels(MlirDialectRegistry registry) {
  mlir::epic::registerValueBoundsModels(*unwrap(registry));
}

MlirValue epicStreamAddBody(MlirOperation stream, intptr_t *firstCarry) {
  auto op = mlir::cast<mlir::epic::StreamOp>(unwrap(stream));
  op.addBody();
  auto carried = op.getIterArgs();
  *firstCarry = carried.empty() ? op.getBody()->getNumArguments() : carried.front().getArgNumber();
  return wrap(mlir::Value(op.getTile()));
}
