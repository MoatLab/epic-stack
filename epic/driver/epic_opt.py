# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import functools
import json
import logging
import subprocess
import textwrap
from pathlib import Path
from typing import Iterable, Sequence

from epic.errors import CompileError, CompilerFault, DriverError
from epic import COMPILER_BUILD_DIR

logger = logging.getLogger(__name__)


EPIC_OPT = COMPILER_BUILD_DIR / "bin" / "epic-opt"

REFUSED_STATUS = 1


def _with_output(summary: str, output: str, command: Sequence[str] = ()) -> str:
    text = f"{summary}\n{textwrap.indent(output.rstrip(), '  ')}"
    return f"{text}\n  command: {' '.join(command)}" if command else text


def _compile_error(phase, summary: str, detail: str, command: Sequence[str] = ()) -> CompileError:
    return CompileError(_with_output(f"{phase} failed: {summary}", detail, command),
                        phase=phase, detail=detail.rstrip())


def epic_opt_argv(args: Iterable[str] = (), model: Path | None = None,
                  profile: Path | None = None) -> list[str]:
    argv = [str(EPIC_OPT)]
    if model is not None:
        argv.append(f"--csd-model={model}")
    if profile is not None:
        argv.append(f"--profile={profile}")
    argv.extend(str(arg) for arg in args)
    return argv


def invoke(ir_text, args, model, profile) -> subprocess.CompletedProcess:
    argv = epic_opt_argv(args, model, profile)
    logger.debug("epic-opt invocation: %s", " ".join(argv))
    return subprocess.run(argv, input=ir_text, capture_output=True, text=True)


def failure(run: subprocess.CompletedProcess, phase, detail):
    if run.returncode < 0:
        return CompilerFault(_with_output(
            f"epic-opt ended on signal {-run.returncode}: {' '.join(run.args)}", detail), detail)
    summary = f"epic-opt exited {run.returncode}"
    if run.returncode == REFUSED_STATUS:
        return _compile_error(phase or "epic-opt", summary,
                              detail or "(epic-opt produced no diagnostic)", run.args)
    return DriverError(_with_output(summary, detail, run.args))


def run_epic_opt(ir_text: str, args: Iterable[str] = (), model: Path | None = None,
                 profile: Path | None = None, *, phase=None) -> subprocess.CompletedProcess:
    run = invoke(ir_text, args, model, profile)
    if run.returncode:
        raise failure(run, phase, run.stderr)
    return run


def listing(name: str, model: Path | None = None) -> str:
    binary = EPIC_OPT.stat()
    return _listing(name, model, (binary.st_ino, binary.st_mtime_ns), model.read_bytes() if model else None)


@functools.lru_cache(maxsize=16)
def _listing(name, model, _binary, _model_contents):
    return run_epic_opt("", [f"--list-{name}"], model).stdout


def execution_facts(ir_text: str, model: Path, profile: Path | None = None,
                    passes: Sequence[str] = ()) -> list[dict]:
    run = run_epic_opt(ir_text, [*passes, "--epic-dump-execution-graph", "-o", "/dev/null"], model, profile)
    return [json.loads(line) for line in run.stdout.splitlines()]
