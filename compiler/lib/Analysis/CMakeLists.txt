# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

add_mlir_library(MLIREpicAnalysis
  BufferAccess.cpp
  CandidateDiagnostics.cpp
  ComputeOps.cpp
  DefUse.cpp
  FlashAccess.cpp
  LoopDependence.cpp
  OnnxMapping.cpp
  SizeAnalysis.cpp
  StreamMemory.cpp
  TaskGraph.cpp
  TilingAnalysis.cpp
  UnitEligibility.cpp
  WorkflowGraph.cpp

  DEPENDS
  EpicOnnxProto

  LINK_LIBS PUBLIC
  MLIREpicDialect
  MLIRIR
  MLIRSupport
  MLIRAffineDialect
  MLIRAnalysis
  MLIRArithDialect
  MLIRArithUtils
  MLIRBufferizationDialect
  MLIRControlFlowDialect
  MLIRDialectUtils
  MLIRFuncDialect
  MLIRFunctionInterfaces
  MLIRLinalgDialect
  MLIRLinalgUtils
  MLIRLoopLikeInterface
  MLIRMemRefDialect
  MLIRPresburger
  MLIRSCFDialect
  MLIRSideEffectInterfaces
  MLIRTensorDialect
  MLIRTransformUtils
  MLIRValueBoundsOpInterface
)
