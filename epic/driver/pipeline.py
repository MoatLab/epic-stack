# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import dataclasses
import json
import logging
from pathlib import Path
from typing import Iterator, Sequence

from epic.errors import DriverError
from epic.driver import epic_opt

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class Phase:
    id: str
    name: str
    pipeline: str | None = None

    def __str__(self) -> str:
        return f"phase {self.id} ({self.name})"


FRONTEND_PHASE = Phase("frontend", "Frontend")


def phases() -> tuple[Phase, ...]:
    pipelines = [Phase(entry["id"], entry["title"], entry["pipeline"])
                 for entry in json.loads(epic_opt.listing("phases"))]
    return (FRONTEND_PHASE, *pipelines)


def phases_through(phase_id: str = "layout") -> tuple[Phase, ...]:
    if phase_id == FRONTEND_PHASE.id:
        return (FRONTEND_PHASE,)
    entries = phases()
    for i, entry in enumerate(entries):
        if entry.id == phase_id:
            return entries[:i + 1]
    raise DriverError(f"unknown phase '{phase_id}'; the pipeline has {', '.join(p.id for p in entries)}")


def phase(phase_id: str) -> Phase:
    return phases_through(phase_id)[-1]


@dataclasses.dataclass(frozen=True)
class PhaseResult:
    phase: Phase
    ir: str
    diagnostics: str
    path: Path | None = None
    makespan_ns: int | None = None
    degraded: bool = False


def run_phase(phase: Phase, ir_text: str, *, model: Path, profile: Path | None = None,
              pipeline_options: str = "") -> PhaseResult:
    result, = run_phases([phase], ir_text, model=model, profile=profile, pipeline_options=pipeline_options)
    return result


def run_phases(entries: Sequence[Phase], ir_text: str, *, model: Path, profile: Path | None,
               pipeline_options: str = "") -> Iterator[PhaseResult]:
    if not entries:
        return
    args = []
    for entry in entries:
        args.extend([f"--{entry.pipeline}", "--epic-print-phase"])
    if pipeline_options:
        args[-2] += f"={pipeline_options}"

    run = epic_opt.invoke(ir_text, [*args, "-o", "/dev/null"], model, profile)
    *modules, tail = run.stdout.split("\0")
    *diagnostics, failure_detail = run.stderr.split("\0")
    completed = len(modules)
    if completed != len(diagnostics) or completed > len(entries):
        if run.returncode:
            raise epic_opt.failure(run, None, failure_detail)
        raise DriverError("epic-opt returned inconsistent phase output")
    for phase, module, detail in zip(entries, modules, diagnostics):
        metadata, ir = module.split("\n", 1)
        if detail.strip():
            logger.debug("%s diagnostics:\n%s", phase, detail.rstrip())
        yield PhaseResult(phase, ir, detail, **json.loads(metadata))
    if run.returncode:
        phase = entries[completed] if completed < len(entries) else None
        raise epic_opt.failure(run, phase, failure_detail)
    if tail or completed != len(entries):
        raise DriverError("epic-opt returned incomplete phase output")
