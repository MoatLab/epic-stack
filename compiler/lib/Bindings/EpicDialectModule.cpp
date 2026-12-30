// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "Bindings/CAPI.h"
#include "Epic/EpicDialect.h"
#include "epic_kernel_abi.h"
#include "mlir-c/RegisterEverything.h"
#include "mlir/Bindings/Python/NanobindAdaptors.h"
#include "mlir/Bindings/Python/Nanobind.h"

namespace nb = nanobind;

// MLIR keeps the first interface model registered for each op.
NB_MODULE(_mlirRegisterEverything, module) {
  module.def("register_dialects", [](MlirDialectRegistry registry) {
    epicRegisterValueBoundsModels(registry);
    mlirRegisterAllDialects(registry);
    mlirDialectHandleInsertDialect(mlirGetDialectHandle__epic__(), registry);
  });
  module.def("register_llvm_translations", [](MlirContext context) { mlirRegisterAllLLVMTranslations(context); });
  mlirRegisterAllPasses();

  auto m = module.def_submodule("epic");
  namespace annot = mlir::epic::annot;
  m.attr("PARAM_ATTRIBUTE") = annot::kParam.str();
  m.attr("READ_AS_INDEX_ATTRIBUTE") = annot::kReadAsIndex.str();
  m.attr("MUTABLE_ATTRIBUTE") = annot::kMutable.str();
  m.attr("UNSIGNED_ATTRIBUTE") = annot::kUnsigned.str();
  m.attr("MUT_ARG_ATTRIBUTE") = annot::kMutArg.str();
  m.attr("RESULT_IS_HANDLE_ATTRIBUTE") = annot::kResultIsHandle.str();
  m.attr("DIM_EXPR_ATTRIBUTE") = annot::kDimExpr.str();
  m.attr("C_INTERFACE_PREFIX") = EPIC_C_INTERFACE_PREFIX;
  m.def("add_stream_body", [](MlirOperation stream) {
    intptr_t firstCarry = 0;
    MlirValue tile = epicStreamAddBody(stream, &firstCarry);
    return nb::make_tuple(tile, firstCarry);
  });
}
