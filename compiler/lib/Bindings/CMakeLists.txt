# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

include(AddMLIRPython)

set(LLVM_OPTIONAL_SOURCES EpicDialectModule.cpp)
add_mlir_public_c_api_library(EpicCAPI
  CAPI.cpp

  LINK_LIBS PUBLIC
  MLIREpicDialect
  MLIRIR
  MLIRSupport
)

add_compile_definitions("MLIR_PYTHON_PACKAGE_PREFIX=epic._mlir.")

set(EPIC_PYTHON_PACKAGE_DIR "${CMAKE_BINARY_DIR}/python_packages/epic/_mlir")

declare_mlir_python_sources(EpicPythonSources SOURCES dialects/epic.py)

set(td_dir "${PROJECT_SOURCE_DIR}/include/Epic")
set(LLVM_TARGET_DEFINITIONS "${td_dir}/EpicOps.td")
mlir_tablegen(dialects/_epic_ops_gen.py -gen-python-op-bindings -bind-dialect=epic
  EXTRA_INCLUDES "${td_dir}")
set(LLVM_TARGET_DEFINITIONS "${td_dir}/EpicDialect.td")
mlir_tablegen(dialects/_epic_enum_gen.py -gen-python-enum-bindings -bind-dialect=epic)

declare_mlir_python_sources(EpicPythonSources.Generated
  ADD_TO_PARENT EpicPythonSources
  ROOT_DIR "${CMAKE_CURRENT_BINARY_DIR}"
  SOURCES dialects/_epic_ops_gen.py dialects/_epic_enum_gen.py
)

declare_mlir_python_extension(EpicPythonSources.Dialect
  MODULE_NAME _mlirRegisterEverything
  ADD_TO_PARENT EpicPythonSources
  ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}"
  SOURCES EpicDialectModule.cpp
  EMBED_CAPI_LINK_LIBS EpicCAPI MLIRCAPIConversion MLIRCAPITransforms
    MLIRCAPIRegisterEverything
)

set(_epic_python_sources
  EpicPythonSources
  MLIRPythonSources
)

add_mlir_python_common_capi_library(EpicPythonCAPI
  INSTALL_COMPONENT EpicPythonModules
  INSTALL_DESTINATION python_packages/epic/_mlir/_mlir_libs
  OUTPUT_DIRECTORY "${EPIC_PYTHON_PACKAGE_DIR}/_mlir_libs"
  RELATIVE_INSTALL_ROOT "../../../.."
  DECLARED_SOURCES ${_epic_python_sources}
)

add_mlir_python_modules(EpicPythonModules
  ROOT_PREFIX "${EPIC_PYTHON_PACKAGE_DIR}"
  MLIR_BINDINGS_PYTHON_NB_DOMAIN epic
  INSTALL_PREFIX "python_packages/epic/_mlir"
  DECLARED_SOURCES ${_epic_python_sources}
  COMMON_CAPI_LINK_LIBS EpicPythonCAPI
)

set(abi "${CMAKE_BINARY_DIR}/python_packages/epic/_abi.py")
add_custom_command(OUTPUT "${abi}"
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/generate_abi.py" "${CMAKE_C_COMPILER}" "${abi}"
  WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}/.."
  DEPENDS generate_abi.py
  DEPFILE "${abi}.d"
  VERBATIM)
add_custom_target(EpicRuntimeBindings DEPENDS "${abi}")
add_dependencies(EpicPythonModules EpicRuntimeBindings)
