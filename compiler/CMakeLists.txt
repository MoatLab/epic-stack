# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.20)
project(epic-mlir LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 17 CACHE STRING "")
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(MLIR REQUIRED CONFIG)
message(STATUS "Using MLIRConfig.cmake in: ${MLIR_DIR}")
message(STATUS "Using LLVMConfig.cmake in: ${LLVM_DIR}")

list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")

include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(HandleLLVMOptions)

set(LLVM_RUNTIME_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/bin)
set(LLVM_LIBRARY_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/lib)

include_directories(${LLVM_INCLUDE_DIRS})
include_directories(${MLIR_INCLUDE_DIRS})
include_directories(${PROJECT_SOURCE_DIR}/include)
include_directories(${PROJECT_SOURCE_DIR}/lib)
include_directories(${PROJECT_BINARY_DIR}/include)
include_directories(${PROJECT_SOURCE_DIR}/../runtime/include)
link_directories(${LLVM_BUILD_LIBRARY_DIR})
add_definitions(${LLVM_DEFINITIONS})

option(EPIC_ENABLE_PYTHON_BINDINGS "Build the epic._mlir Python package with the Epic dialect" ON)
if(EPIC_ENABLE_PYTHON_BINDINGS)
  include(MLIRDetectPythonEnv)
  mlir_configure_python_dev_packages()
endif()

set(Protobuf_USE_STATIC_LIBS ON)
find_package(Protobuf REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
execute_process(
  COMMAND "${Python3_EXECUTABLE}" -c
    "from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec('onnx').origin).with_name('onnx.proto'))"
  OUTPUT_VARIABLE ONNX_PROTO OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
add_library(EpicOnnxProto STATIC)
protobuf_generate(TARGET EpicOnnxProto APPEND_PATH PROTOS "${ONNX_PROTO}"
  PROTOC_OUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/include")
target_link_libraries(EpicOnnxProto PUBLIC protobuf::libprotobuf-lite)
set_target_properties(EpicOnnxProto PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_subdirectory(include/Epic)
add_subdirectory(lib/Model)
add_subdirectory(lib/Dialect)
add_subdirectory(lib/Analysis)
add_subdirectory(lib/Transforms)
if(EPIC_ENABLE_PYTHON_BINDINGS)
  get_filename_component(EPIC_ROOT "${PROJECT_SOURCE_DIR}/.." REALPATH)
  find_program(EPIC_MAKE NAMES gmake make REQUIRED)
  add_custom_target(EpicRuntime
    COMMAND "${EPIC_MAKE}" -C "${EPIC_ROOT}/runtime" "OUT=${CMAKE_BINARY_DIR}/runtime" "CC=${CMAKE_C_COMPILER}"
    BYPRODUCTS runtime/libepic_rt.so runtime/libepic_record.so runtime/libepic_device.so
    VERBATIM)
  add_subdirectory(lib/Bindings)
  add_dependencies(EpicPythonModules EpicRuntime)
  file(CONFIGURE OUTPUT "${CMAKE_BINARY_DIR}/env.sh" CONTENT [=[
export EPIC_COMPILER_BUILD_DIR='@CMAKE_BINARY_DIR@'
export MLIR_INSTALL='@LLVM_INSTALL_PREFIX@'
export PATH='@CMAKE_BINARY_DIR@/bin':"$PATH"
export PYTHONPATH='@EPIC_ROOT@'${PYTHONPATH:+":$PYTHONPATH"}
]=] @ONLY)
endif()

option(BUILD_TESTING "Build the Epic regression tests" ON)
set(LLVM_LINK_COMPONENTS Support)

function(add_epic_opt target)
  add_llvm_executable(${target} epic-opt.cpp)

  target_compile_definitions(${target} PRIVATE EPIC_BUILD_TYPE="$<CONFIG>")
  llvm_update_compile_flags(${target})
  target_link_libraries(${target} PRIVATE
    MLIREpicModel
    MLIREpicDialect
    MLIREpicTransforms
    MLIRIR
    MLIROptLib
    MLIRPass
    MLIRRegisterAllDialects
    MLIRRegisterAllExtensions
    MLIRRegisterAllPasses
    MLIRSupport
  )

  mlir_check_all_link_libraries(${target})
endfunction()

add_epic_opt(epic-opt)
if(BUILD_TESTING AND EXISTS "${PROJECT_SOURCE_DIR}/../tests/compiler/CMakeLists.txt")
  add_epic_opt(epic-test-opt)
  add_subdirectory(../tests/compiler test)
endif()
