# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import dataclasses
import functools
import json
import types
from typing import Mapping
from pathlib import Path

from epic import REPO_ROOT
from epic.errors import DriverError
from epic.driver import epic_opt


MODELS_DIR = REPO_ROOT / "config/models"
DEFAULT_CSD_MODEL = MODELS_DIR / "csd-8ch.json"


def resolve_model(explicit: Path | str | None = None) -> Path:
    path = Path(explicit) if explicit is not None else DEFAULT_CSD_MODEL
    if not path.is_file():
        raise DriverError(f"CSD machine model '{path}' does not exist")
    return path


@dataclasses.dataclass(frozen=True)
class LlvmTarget:
    triple: str
    features: str
    abi: str
    isa: str
    min_vector_bits: int = 0


@dataclasses.dataclass(frozen=True)
class ComputeUnit:
    name: str
    kind: str
    is_control: bool
    backend: str | None
    target: LlvmTarget | None
    direct_flash: bool = False


RESOURCE_LISTING_FILE = "resources.json"


@dataclasses.dataclass(frozen=True)
class Resources:
    listing: str
    by_name: Mapping[str, ComputeUnit]
    model: str
    page_bytes: int
    rows: dict

    @property
    def machine(self):
        return self.rows[None]

    @property
    def geometry(self):
        dies = self.machine["dies"]
        return dies["rows"], dies["servers"]

    @property
    def heterogeneous(self):
        return any(not unit.is_control and self.rows[unit.kind]["core"]["rows"]
                   for unit in self.by_name.values())

    @property
    def control(self) -> ComputeUnit:
        return next(unit for unit in self.by_name.values() if unit.is_control)


@functools.lru_cache(maxsize=16)
def decode_resources(listing: str) -> Resources:
    spec = json.loads(listing)
    by_name = {}
    for row in spec["units"]:
        target = LlvmTarget(**row["target"]) if "target" in row else None
        name = row["name"]
        by_name[name] = ComputeUnit(name, row["kind"], row["control"], row["backend"], target, row["direct_flash"])
    rows = {}
    for row in spec["resources"]:
        rows.setdefault(row["unit"], {})[row["kind"]] = row
    return Resources(listing, types.MappingProxyType(by_name), spec["model"], spec["page_bytes"], rows)


def resources_for(model: str | Path) -> Resources:
    return decode_resources(epic_opt.listing("resources", Path(model)))


def compiled_resources(directory: Path) -> Resources:
    return decode_resources((directory / RESOURCE_LISTING_FILE).read_text())
