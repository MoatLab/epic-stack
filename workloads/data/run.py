# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Callable

import numpy as np

from epic.driver import compilation, machine
from epic.errors import SimulationError
from tools.sim import execute
from workloads.data import Call, Spec


def _compare(name, actual, expected):
    if np.ma.isMaskedArray(actual) and not np.array_equal(np.ma.getmaskarray(actual), np.ma.getmaskarray(expected)):
        raise SimulationError(f"{name} mask differs from the reference")
    if np.shape(actual) != np.shape(expected) or not np.ma.allequal(actual, expected):
        raise SimulationError(f"{name} differs from the reference")


def check_results(results, references):
    for i, (actual, expected) in enumerate(zip(results, references, strict=True)):
        _compare(f"result{i}", actual, expected)


@dataclass(frozen=True)
class Batch:
    calls: list[Call]
    concurrent: bool = False
    check: Callable | None = None

    def __call__(self, program):
        snapshots = []
        arguments = [call.arguments for call in self.calls]
        outputs, objects = execute.run_calls(program, arguments, self.concurrent,
                                             on_complete=snapshots.append if self.check else None)
        updates = {}
        for call, results in zip(self.calls, outputs, strict=True):
            check_results(results, call.results)
            for name, expected in call.objects.items():
                updates[id(call.arguments[name])] = name, expected
        if not self.concurrent:
            for key, (name, expected) in updates.items():
                _compare(name, objects[key], expected)
        if self.check:
            actual = {name: objects[key] for key, (name, _) in updates.items()}
            if error := self.check(snapshots, actual):
                raise AssertionError(error)


@dataclass(frozen=True)
class Case:
    spec: Spec
    model: Path = machine.MODELS_DIR / "arm-only.json"

    @cached_property
    def heterogeneous(self):
        return machine.resources_for(self.model).heterogeneous

    def sequence(self, args):
        return Batch(self.spec.reference(args), self.spec.concurrent)

    def compile(self, directory, *, profile=None, **options):
        result = compilation.compile(self.spec.function, csd_model=self.model, build_dir=Path(directory).resolve(),
                                     profile=profile or self.spec.profile, **options)
        return execute.Simulation(result)
