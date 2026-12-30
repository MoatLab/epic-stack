# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

import logging
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUILD_DIR = REPO_ROOT / "build"
COMPILER_BUILD_DIR = Path(os.environ.get("EPIC_COMPILER_BUILD_DIR", DEFAULT_BUILD_DIR / "compiler")).resolve()
RUNTIME_BUILD_DIR = COMPILER_BUILD_DIR / "runtime"
RUNTIME_DIR = REPO_ROOT / "runtime"
RUNTIME_INCLUDE = RUNTIME_DIR / "include"
DEVICE_RUNTIME_DIR = RUNTIME_DIR / "device"
WORKLOAD_LIB_DIR = REPO_ROOT / "workloads/lib"


def display_path(path) -> str:
    resolved = Path(path).resolve()
    return str(resolved.relative_to(REPO_ROOT) if resolved.is_relative_to(REPO_ROOT) else resolved)


MLIR_PACKAGE_ROOT = COMPILER_BUILD_DIR / "python_packages" / "epic"

if not (MLIR_PACKAGE_ROOT / "_mlir" / "dialects" / "epic.py").exists():
    raise ImportError(f"the epic._mlir Python package is not built at {MLIR_PACKAGE_ROOT}")
__path__.append(str(MLIR_PACKAGE_ROOT))

logging.getLogger(__name__).addHandler(logging.NullHandler())

from epic.dsl import *
from epic.device import Device
from epic.driver.compilation import compile

__all__ = ["compile", "offload", "inline", "extern", "dynamic_dim", "Device"]
