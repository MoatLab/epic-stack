# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

import json
import multiprocessing
import os
import tempfile
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from epic import RUNTIME_BUILD_DIR, device
from epic.driver import machine
from epic.errors import EpicError
from . import npu_graphs


INPROC = RUNTIME_BUILD_DIR / "libepic_rt.so"
RECORDER = RUNTIME_BUILD_DIR / "libepic_record.so"


def environment(directory, *, timings=None, trace=None):
    path = directory.resolve() / machine.RESOURCE_LISTING_FILE
    env = {"EPIC_HOST_RESOURCES": str(path), "EPIC_HOST_TIMED": "1" if timings else "0"}
    if timings:
        env["EPIC_HOST_TIMINGS"] = str(timings.resolve())
    if trace:
        env["EPIC_HOST_TRACE"] = str(trace.resolve())
    return env


def timed_calls(path):
    with open(path) as stream:
        calls = sorted(map(json.loads, stream), key=lambda c: c["call"])
    if any(c["call"] != i for i, c in enumerate(calls)):
        raise ValueError(f"missing or duplicate call IDs in {path}")
    return calls


def stage_inputs(program, arguments, resources):
    slots = [row for row in program.input_slots if row.persistent]
    objects, mutations = {}, {}
    inputs = []
    for given in arguments:
        values = given.copy()
        for row in slots:
            value = given[row.param]
            identity = id(value), row.location
            if identity not in objects:
                objects[identity] = program.stage_input(row, value, resources)
            values[row.param] = objects[identity]
        for name in program.signature.mut_params:
            mutations[id(given[name])] = given[name], values[name]
        inputs.append(values)
    return inputs, mutations


def run_calls(program, arguments, concurrent=False, *, on_complete=None, read_back=True):
    device = program.device
    retained = [row for row in program.result_slots if row.persistent]
    with ExitStack() as resources:
        inputs, mutations = stage_inputs(program, arguments, resources)
        calls = []
        with ExitStack() as pending:
            for values in inputs:
                bound, results = program.invoke_bound(values, resources, pending if concurrent else None)
                calls.append((bound, results))
                for row in retained:
                    resources.callback(device.release, results[row.index])
                if on_complete and not concurrent:
                    on_complete(device.call_stats())
        if on_complete and concurrent:
            on_complete(device.call_stats())
        if not read_back:
            return

        outputs, updates = [], {}
        for bound, results in calls:
            for row in retained:
                value = row.allocate(bound)
                device.read_into(results[row.index], value)
                results[row.index] = value
            outputs.append(program.signature.results(results) if program.signature.packed else results)
        for identity, (original, binding) in mutations.items():
            if binding is original:
                updates[identity] = original
            else:
                updates[identity] = np.empty_like(original, order="C")
                device.read_into(binding, updates[identity])
        return outputs, updates


class Simulation:
    def __init__(self, result):
        self.result = result
        self.graphs = [npu_graphs.Graph(path) for path in result.backend.onnx_files]

    def run_sequences(self, sequences, library, env=()):
        os.chdir(self.result.build_dir)
        for name in ("EPIC_HOST_TRACE", "EPIC_LAUNCH_DUMP", "EPIC_LAUNCH_RECORD"):
            os.environ.pop(name, None)
        os.environ.update(env)
        runtime = device.Device(_runtime=library)
        host = runtime._library
        with ExitStack() as resources:
            if hasattr(host, "epic_launch_dump_begin"):
                host.epic_launch_dump_begin.restype = host.epic_launch_dump_end.restype = None
                evaluate = npu_graphs.evaluator(self.graphs)
                host.epic_launch_dump_begin(evaluate)
                resources.callback(host.epic_launch_dump_end)
            compiled = runtime.load(self.result)
            for sequence in sequences:
                sequence(compiled)

    def run(self, sequences, library, env=()):
        def execute():
            os.dup2(log.fileno(), 2)
            self.run_sequences(sequences, library, env)

        with tempfile.TemporaryFile() as log:
            child = multiprocessing.get_context("fork").Process(target=execute)
            child.start()
            child.join()
            log.seek(0)
            output = log.read().decode(errors="replace")
        if child.exitcode:
            raise EpicError(f"{self.result.workload}: exit {child.exitcode}\n{output}")
        return output

    def run_timed(self, sequences, library=INPROC, trace=None):
        directory = self.result.build_dir
        with tempfile.TemporaryDirectory(dir=directory) as run:
            timings = Path(run) / "calls.jsonl"
            log = self.run(sequences, library, environment(directory, timings=timings, trace=trace))
            calls = timed_calls(timings)
        expected = sum(len(sequence.calls) for sequence in sequences)
        if len(calls) != expected or any(c["status"] or c["program"] != self.result.workload for c in calls):
            raise EpicError(f"expected {expected} successful timed calls to {self.result.workload}\n{log}")
        return calls
