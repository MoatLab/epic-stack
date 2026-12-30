# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

"""Record one workload invocation for NFP and NPU timing replay."""

import collections
import os
import statistics
from functools import cached_property
from pathlib import Path

from epic import _abi, display_path
from epic.driver import compilation, machine, toolchain
from epic.errors import EpicError
from tools.sim import execute, replay

RECORDING = "recording.bin"


def is_graph(worker):
    return worker.header["unit_id"] == _abi.EPIC_UNIT_NPU


def choose_workers(workers, profile):
    candidates = [(w, set(w.steps)) for w in profile]
    available = set().union(*(steps for _, steps in candidates))
    required = available if workers is profile else {step for w in workers for step in w.steps}
    missing = required - available
    fallback = collections.defaultdict(list)
    for step in missing:
        fallback[step[:2]].append(step)
    if fallback:
        if absent := fallback.keys() - {step[:2] for step in available}:
            kernel, site = min(absent)
            raise EpicError(f"no samples for kernel {kernel}, site {site}. "
                            "Profile a representative input or record this call directly.")
        for _, steps in candidates:
            steps.update({step[:2] for step in steps} & fallback.keys())
        for kernel, site in sorted(fallback):
            print(f"   kernel {kernel}: using site {site} mean for unseen transitions")

    needed = (required - missing) | fallback.keys()
    chosen = []
    while needed:
        worker, steps = max(candidates, key=lambda entry: (len(entry[1] & needed), len(entry[0].ops)))
        chosen.append(worker)
        needed -= steps
    return chosen, fallback


def gem5_times(workers, recorder):
    launches = {int(worker.header["dump"]): worker for worker in workers}
    times = recorder.times
    if missing := launches.keys() - times.keys():
        import epic_gem5
        print(f"   gem5 launches: {len(missing)}")
        out = recorder.out
        traces = epic_gem5.run_launches(recorder.worker, out / "dump", out / "gem5", sorted(missing))
        for number, path in traces.items():
            times[number] = epic_gem5.compute_times(launches[number].ops, epic_gem5.read_events(path))
    return (times[n] for n in launches)


def set_compute_times(workers, profile_workers, recorder):
    chosen, fallback = choose_workers(workers, profile_workers)
    samples = collections.defaultdict(list)
    for worker, durations in zip(chosen, gem5_times(chosen, recorder), strict=True):
        for step, ns in zip(worker.steps, durations, strict=True):
            samples[step].append(ns)
            if step[:2] in fallback:
                samples[step[:2]].append(ns)

    mean = {step: round(statistics.fmean(times)) for step, times in samples.items()}
    for site, steps in fallback.items():
        mean.update(dict.fromkeys(steps, mean[site]))
    for worker in workers:
        worker.ops["compute_ns"] = [mean[step] for step in worker.steps]


def graph_key(worker):
    dim_sizes = worker.ops["offset"][worker.ops["kind"] == _abi.REPLAY_DIM_SIZE]
    return int(worker.header["kernel_index"]), tuple(dim_sizes.tolist())


class Recorder:
    def __init__(self, function, model, out, profile=None, sources=None):
        self.out = out.resolve()
        result = compilation.compile(function, csd_model=model, build_dir=self.out / "compile", profile=profile,
                                     sources=sources, optimize_host=True, mode=compilation.BuildMode.DEVICE)
        self.program = execute.Simulation(result)
        self.graph_times = {}
        self.times = {}
        self.resources = result.backend.resources

    @cached_property
    def worker(self):
        import epic_gem5
        images = {name: image.path for name, image in self.program.result.backend.images.items()}
        return epic_gem5.prepare_worker(self.resources, images, self.out / "gem5")

    def dump(self, sequence, directory):
        env = execute.environment(self.out / "compile")
        env.update(EPIC_HOST_PPN_GROUPING="channel", EPIC_LAUNCH_DUMP=prepare_dump(directory))
        self.program.run([sequence], execute.RECORDER, env)

    def capture(self, sequence, *, dump=True):
        path = self.out / RECORDING
        env = execute.environment(self.out / "compile")
        env.update(EPIC_HOST_PPN_GROUPING="rotate", EPIC_LAUNCH_RECORD=str(path))
        if dump:
            self.times.clear()
            env["EPIC_LAUNCH_DUMP"] = prepare_dump(self.out / "dump")
        self.program.run([sequence], execute.RECORDER, env)
        recording = bytearray(path.read_bytes())
        return recording, replay.read_workers(recording), Path(f"{path}.layout").read_bytes()

    def record(self, sequence, trace):
        self.write_trace(trace, self.capture(sequence))

    def write_trace(self, trace, capture, profile=None):
        recording, workers, layout = capture
        if not workers:
            raise EpicError("no NFP or NPU kernel ran for this input")
        graphs, nfp = collections.defaultdict(list), []
        for worker in workers:
            if is_graph(worker):
                graphs[graph_key(worker)].append(worker)
            else:
                nfp.append(worker)
        if nfp:
            samples = nfp if profile is None else [w for w in profile[1] if not is_graph(w)]
            set_compute_times(nfp, samples, self)
        graph_times = self.graph_times
        for key in sorted(graphs.keys() - graph_times.keys()):
            import epic_onnxim
            kernel_index, values = key
            kernel = self.program.graphs[kernel_index]
            dims = dict(zip(kernel.dims, values, strict=True))
            graph_times[key] = epic_onnxim.compute_ns(kernel.path, dims, self.out / "onnxim", len(graph_times))
        for key, group in graphs.items():
            ns = graph_times[key]
            for worker in group:
                worker.ops["compute_ns"][-1] = ns
        trace.parent.mkdir(parents=True, exist_ok=True)
        header = replay.header(self.resources.geometry, len(layout))
        with trace.open("wb") as output:
            output.writelines((header, layout, recording))
        written = sum(int(worker.header["data_bytes"]) for worker in workers)
        print(f"   {display_path(trace)}: {len(workers)} workers, "
              f"{sum(len(worker.ops) for worker in workers)} ops, {written} bytes written into SLM")


def prepare_dump(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for stale in [*directory.glob("launch-*.bin"), directory / "flash.img"]:
        stale.unlink(missing_ok=True)
    return str(directory)


def record(function, inputs, trace, *, model=machine.DEFAULT_CSD_MODEL, profile=None, sources=None, build_dir):
    if toolchain.ON_NVME or "EPIC_HOST_TRACE" in os.environ:
        raise EpicError("record locally with EPIC_NVME_NAMESPACE and EPIC_HOST_TRACE unset")

    def invoke(program):
        values = program.bind_arguments((), inputs)
        execute.run_calls(program, [values], read_back=False)

    recorder = Recorder(function, model, Path(build_dir), profile, sources)
    recorder.record(invoke, Path(trace))
