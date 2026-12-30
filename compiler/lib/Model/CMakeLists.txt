# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

add_mlir_library(MLIREpicModel
  CsdModel.cpp
  Profile.cpp
  RuntimeResources.cpp

  LINK_COMPONENTS
  TargetParser

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRSupport
)
