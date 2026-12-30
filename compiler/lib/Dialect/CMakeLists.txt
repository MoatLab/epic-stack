# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

add_mlir_dialect_library(MLIREpicDialect
  EpicBufferization.cpp
  EpicComputeOps.cpp
  EpicDialect.cpp
  EpicOps.cpp
  EpicKernelAbi.cpp
  EpicStreamOps.cpp
  EpicValueBounds.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/Epic

  DEPENDS
  EpicOpsIncGen

  LINK_LIBS PUBLIC
  MLIREpicModel
  MLIRIR
  MLIRSupport
  MLIRAffineDialect
  MLIRArithDialect
  MLIRArithUtils
  MLIRBufferizationDialect
  MLIRBufferizationTransforms
  MLIRCallInterfaces
  MLIRControlFlowInterfaces
  MLIRDestinationStyleOpInterface
  MLIRDialectUtils
  MLIRFuncDialect
  MLIRFunctionInterfaces
  MLIRInferTypeOpInterface
  MLIRLoopLikeInterface
  MLIRMemRefDialect
  MLIRSCFDialect
  MLIRSideEffectInterfaces
  MLIRTensorDialect
  MLIRValueBoundsOpInterface
  MLIRViewLikeInterface
)
