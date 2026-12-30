# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import dataclasses
import enum
import json
from pathlib import Path
from typing import Callable, Sequence

from epic import DEFAULT_BUILD_DIR, RUNTIME_INCLUDE
from epic.frontend.extern import write_header
from epic.frontend.ir import Program
from epic.errors import COMPILE_ERRORS, DriverError
from epic.signature import Signature
from epic.driver.epic_opt import run_epic_opt
from epic.driver.machine import ComputeUnit, LlvmTarget, RESOURCE_LISTING_FILE, Resources, resolve_model, resources_for
from epic.driver.pipeline import FRONTEND_PHASE, Phase, PhaseResult, phases_through, run_phase, run_phases
from epic.driver.toolchain import emit_object, link_image, link_program

PROGRAM_FILE = "program.json"


class BuildMode(enum.Enum):
    DEVICE = "device"
    HOST = "host"
    CONTROL = "control"


@dataclasses.dataclass(frozen=True)
class UnitImage:
    unit: ComputeUnit
    lowered: PhaseResult
    path: Path
    host_image: Path | None


@dataclasses.dataclass(frozen=True)
class BackendOutputs:
    resources: Resources
    images: dict[str, UnitImage]
    onnx_files: list[Path]
    handler: Path
    call_record: dict
    cc: str
    extern_sources: Sequence[Path]

    def link_args(self) -> list[str]:
        args = [f"-I{RUNTIME_INCLUDE}", f"-I{self.handler.parent}"]
        for name, image in self.images.items():
            if image.host_image is None:
                raise DriverError(f"cannot link the {name} target object into a host program")
            args.append(str(image.host_image))
        return args


@dataclasses.dataclass
class CompileResult:
    workload: str
    model: Path
    profile: Path | None
    build_dir: Path
    results: list[PhaseResult]
    signature: Signature
    backend: BackendOutputs | None = None
    library: Path | None = None
    handler_library: Path | None = None

    @property
    def ir(self) -> str:
        return self.results[-1].ir

    def ir_at(self, phase_id: str) -> str:
        return self.phase_result(phase_id).ir

    def phase_result(self, phase_id: str) -> PhaseResult:
        for result in self.results:
            if result.phase.id == phase_id:
                return result
        raise KeyError(phase_id)


def _write_ir(result: PhaseResult, build_dir: Path, suffix: str = "") -> PhaseResult:
    path = build_dir / f"{result.phase.id}{suffix}.mlir"
    path.write_text(result.ir)
    return dataclasses.replace(result, path=path)


def compile(
    workload: Callable, *, stop_after: str | None = None,
    profile: Path | str | None = None, csd_model: Path | str | None = None, build_dir: Path | None = None,
    sources: Sequence[Path] | None = None, optimize_host: bool = False,
    cc: str | None = None, mode: BuildMode | None = None) -> CompileResult:
    """Link a loadable program, or stop after generating IR or target code."""
    from epic.lowering.module import mlir_text

    program = getattr(workload, "program", None)
    if not isinstance(program, Program):
        raise TypeError(f"{workload!r} is not marked with @epic.offload")
    name = program.name
    model = resolve_model(csd_model)
    steps = phases_through("backend" if stop_after is None else stop_after)
    stop = steps[-1]
    emit = stop.id == "backend"
    directory = Path(build_dir) if build_dir is not None else DEFAULT_BUILD_DIR / name
    profile = Path(profile) if profile is not None else None
    text = program.cached(mlir_text)
    directory.mkdir(parents=True, exist_ok=True)
    results = [_write_ir(PhaseResult(FRONTEND_PHASE, text, ""), directory)]
    try:
        entries = steps[1:-1] if emit else steps[1:]
        for step in run_phases(entries, text, model=model, profile=profile):
            results.append(_write_ir(step, directory))
        build = CompileResult(name, model, profile, directory, results, program.signature)
        if not emit:
            return build

        link = stop_after is None
        mode = mode or (BuildMode.CONTROL if link else BuildMode.DEVICE)
        _emit_backend(build, stop, program, mode, link=link,
                      optimize_host=optimize_host, cc=cc if cc is not None else program.cc,
                      sources=sources if sources is not None else program.sources)
        return build
    except (*COMPILE_ERRORS, FileNotFoundError) as error:
        error.results = results
        raise


def _emit_backend(build: CompileResult, phase: Phase, program: Program, mode: BuildMode, *,
                  link: bool, optimize_host: bool, cc: str, sources: Sequence[Path]):
    directory, layout = build.build_dir, build.ir
    handler = directory / f"{build.workload}_handler.c"
    slots = directory / f"{build.workload}_slots.json"
    externs = {decl.name for decl in program.extern_decls}
    write_header(program.extern_decls, directory)
    resources = resources_for(build.model)
    (directory / RESOURCE_LISTING_FILE).write_text(resources.listing)
    options = f'dir="{directory}"'
    if mode is BuildMode.CONTROL:
        options += " control-only=true"
    run_epic_opt(layout, [f"--epic-emit-program={options}", "-o", "/dev/null"], build.model, phase=phase)
    record = json.loads(slots.read_text())[build.workload]

    def image(unit: ComputeUnit, tables: Path, target: LlvmTarget | None):
        suffix = "" if unit.is_control else f"_{unit.name}"
        host = unit.target is not None and target is None
        output = directory / "host" if host else directory
        if host:
            output.mkdir(exist_ok=True)
        options = f"target={unit.name}" + (" host=true" if host else "")
        result = run_phase(phase, layout, model=build.model, profile=build.profile, pipeline_options=options)
        lowered = _write_ir(result, output, suffix)
        if unit.is_control:
            build.results.append(lowered)
        obj = emit_object(phase, build.workload + suffix, lowered.ir, output, target, optimize_host)
        path = link_image(phase, unit, obj, tables, target=target, externs=externs, sources=sources, cc=cc)
        return lowered, path

    images, graphs = {}, []
    for entry in record["targets"]:
        if "onnx_files" in entry:
            graphs.extend(directory / file for file in entry["onnx_files"])
            continue
        name = entry["unit"]
        unit = resources.by_name[name]
        tables = directory / entry["tables"]
        target = unit.target if mode is BuildMode.DEVICE else None
        lowered, path = image(unit, tables, target)
        host_image = None if target else path
        if link and target:
            _, host_image = image(unit, tables, None)
        images[name] = UnitImage(unit, lowered, path, host_image)

    build.backend = BackendOutputs(resources, images, graphs, handler, record, cc, sources)
    manifest = {"program": build.workload, "handler": handler.name, "slots": slots.name,
                "onnx_files": [path.name for path in graphs],
                "images": {name: obj.path.name for name, obj in images.items()
                           if mode is BuildMode.DEVICE or not obj.unit.target}}
    (directory / PROGRAM_FILE).write_text(json.dumps(manifest, indent=2) + "\n")
    if link:
        build.library, build.handler_library = link_program(build, externs)
