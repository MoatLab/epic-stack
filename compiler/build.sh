#!/usr/bin/env bash
# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

set -euo pipefail

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
MLIR_INSTALL="${MLIR_INSTALL:-${SRC_DIR%/*/*}/toolchains/llvm-23.1.7}"
BUILD_DIR="${BUILD_DIR:-${SRC_DIR%/*}/build/compiler}"

LAUNCHER=()
if command -v ccache >/dev/null; then
  LAUNCHER=(-DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_C_COMPILER_LAUNCHER=ccache)
fi

cmake -G Ninja -S "$SRC_DIR" -B "$BUILD_DIR" "${LAUNCHER[@]}" \
  -DMLIR_DIR="$MLIR_INSTALL/lib/cmake/mlir" \
  -DLLVM_DIR="$MLIR_INSTALL/lib/cmake/llvm" \
  -DCMAKE_BUILD_TYPE="${CMAKE_BUILD_TYPE:-Release}"

if [[ $# -eq 0 ]]; then
  set -- EpicPythonModules epic-opt
fi
ninja -C "$BUILD_DIR" "$@"
