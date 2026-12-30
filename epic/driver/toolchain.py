# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import functools
import hashlib
import json
import logging
import os
import platform
import subprocess
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Iterable, Sequence

from epic import REPO_ROOT, RUNTIME_BUILD_DIR, RUNTIME_DIR, RUNTIME_INCLUDE, display_path
from epic.errors import DriverError, EpicError
from epic.driver.epic_opt import _compile_error, _with_output
from epic.driver.machine import ComputeUnit, LlvmTarget
from epic.driver.pipeline import Phase

if TYPE_CHECKING:
    from epic.driver.compilation import CompileResult

logger = logging.getLogger(__name__)


TOOLCHAINS = REPO_ROOT.parent / "toolchains"
MLIR_INSTALL = Path(os.environ.get("MLIR_INSTALL", TOOLCHAINS / "llvm-23.1.7"))
CROSS_LLVM = Path(os.environ.get("EPIC_CROSS_LLVM", TOOLCHAINS / "clang-23.1.7"))
CROSS_GCC_PREFIX = Path(os.environ.get("EPIC_RISCV_ELF", REPO_ROOT.parent / "sim/riscv-elf"))


def _undefined_symbols(obj: Path) -> set[str]:
    undefined = run_command([str(_llvm_tool("llvm-nm")), "-u", "--format=just-symbols", str(obj)],
                            f"llvm-nm could not read {display_path(obj)}").split()
    return set(undefined)


def c_compiler_argv(llvm_target: LlvmTarget | None, cc: str) -> list[str]:
    if llvm_target is None:
        return [cc]
    isa_flags = [f"-march={llvm_target.isa}"] if llvm_target.isa else []
    abi_flags = [f"-mabi={llvm_target.abi}"] if llvm_target.abi else []
    return [str(_llvm_tool("clang", llvm_target)), f"--target={llvm_target.triple}",
            f"--gcc-toolchain={CROSS_GCC_PREFIX}", *isa_flags, *abi_flags]


MEM_FUNCS = frozenset({"memcpy", "memmove", "memset", "memcmp"})

RUNTIME_STUB = """\
#define BUFFER(symbol) _mlir_ciface_##symbol
#define VOID(symbol) symbol
#define INDEX(symbol) symbol
#define {entries}(RESULT, symbol, ...) void RESULT(symbol)(void) {{}}
#include "epic_rt_abi.def"
"""


def _writable_symbols(image: Path) -> list[str]:
    output = run_command([str(_llvm_tool("llvm-readobj")), "--elf-output-style=JSON",
                          "--sections", "--symbols", str(image)],
                         f"llvm-readobj could not read {display_path(image)}")
    obj, = json.loads(output)
    writable = set()
    for item in obj["Sections"]:
        section = item["Section"]
        flags = {flag["Name"] for flag in section["Flags"]["Flags"]}
        # The loader finishes writing .data.rel.ro before any program call.
        name = section["Name"]["Name"]
        if name == ".data.rel.ro" or name.startswith(".data.rel.ro."):
            continue
        if {"SHF_WRITE", "SHF_ALLOC"} <= flags:
            writable.add(section["Index"])
    names = []
    for item in obj["Symbols"]:
        symbol = item["Symbol"]
        if symbol["Type"]["Name"] == "Section":
            continue
        section = symbol["Section"]
        if section["Value"] in writable or section["Name"] == "Common":
            names.append(symbol["Name"]["Name"])
    return names


def _check_image(phase: Phase, unit: ComputeUnit, image: Path, extern_names: Iterable[str], cc: str,
                 target: LlvmTarget | None) -> None:
    nfp = unit.kind == "nfp" and target and target.triple.startswith("riscv")
    memory = [str(RUNTIME_DIR / "nfp/memory.c")] if nfp else []
    stub_names = set() if nfp else MEM_FUNCS.union(extern_names)
    if unit.is_control:
        stub_names |= {"__errno"}  # newlib's libm takes it from the C library
    entries = "EPIC_RT_ENTRY" if unit.is_control else "EPIC_RT_WORKER_ENTRY"
    stub = (RUNTIME_STUB.format(entries=entries)
            + "".join(f"void {name}(void) {{}}\n" for name in sorted(stub_names)))
    # --allow-shlib-undefined keeps the linker from searching the C library that
    # libm.so and libgcc_s.so name as a dependency.
    libs = ["-lm"] if unit.is_control else []
    link_check = subprocess.run(
        [*c_compiler_argv(target, cc), "-nostartfiles", "-nolibc", "-ffreestanding",
         f"-I{RUNTIME_INCLUDE}", "-Wl,--entry=0,--allow-shlib-undefined", "-o", os.devnull,
         str(image), *memory, "-x", "c", "-", *libs],
        input=stub, capture_output=True, text=True)
    problems = []
    if link_check.returncode != 0:
        provider = "the runtime" if unit.is_control else "the worker runtime"
        problems.append(f"it does not link with {provider} and the program's externs "
                        f"define:\n{link_check.stderr}")
    writable = _writable_symbols(image)
    if writable:
        problems.append(f"it defines writable data {', '.join(writable)}, which every "
                        f"call of the program running at once would share")
    if problems:
        raise _compile_error(
            phase, f"unit '{unit.name}' cannot load {display_path(image)}", "\n".join(problems))


def _llvm_tool(name: str, llvm_target: LlvmTarget | None = None) -> Path:
    tools = MLIR_INSTALL / "bin" if llvm_target is None else CROSS_LLVM / "bin"
    return tools / name


def _driver_error(summary: str, output: str, command: Sequence[str]) -> DriverError:
    return DriverError(_with_output(summary, output, command))


def run_command(argv: Sequence[str], failure: str, input: str | None = None,
                error: Callable[[str, str, Sequence[str]], EpicError] = _driver_error) -> str:
    logger.debug("tool invocation: %s", " ".join(argv))
    completed = subprocess.run(argv, input=input, capture_output=True, text=True)
    if completed.returncode != 0:
        raise error(failure, completed.stderr, argv)
    return completed.stdout


def compile_sources(phase: Phase, unit: ComputeUnit, compiler: Sequence[str],
                    sources: Iterable, directory: Path, prefix: str = "") -> list[str]:
    objects = []
    for number, source in enumerate(map(Path, sources)):
        if source.suffix != ".o":
            obj = directory / f"{prefix}{number}_{source.stem}.o"
            run_command([*compiler, "-c", str(source), "-o", str(obj)],
                        f"the C compiler of unit '{unit.name}' rejected {source}",
                        error=functools.partial(_compile_error, phase))
            source = obj
        objects.append(str(source))
    return objects


def link_image(phase: Phase, unit: ComputeUnit, obj: Path, tables: Path, *,
               target: LlvmTarget | None, externs: set[str], sources: Sequence[Path], cc: str) -> Path:
    directory = obj.parent
    compiler = c_compiler_argv(target, cc)
    flags = ["-nostdlib", "-O2", "-fPIC", "-fno-stack-protector", "-U_FORTIFY_SOURCE",
             f"-I{RUNTIME_INCLUDE}", f"-I{tables.parent}"]
    if not unit.is_control:
        flags.append("-ffreestanding")

    called = externs & _undefined_symbols(obj) if externs else set()
    private_objects = []
    if called and not unit.is_control:
        private_objects = compile_sources(phase, unit, [*compiler, *flags, "-fvisibility=hidden"],
                                          sources, directory, obj.stem + "_")

    image = directory / f"{obj.stem}_image.o"
    run_command([*compiler, "-r", *flags, "-o", str(image), str(obj), str(tables), *private_objects],
                f"{phase} failed: the C compiler could not link the image of unit '{unit.name}'")
    if private_objects:
        run_command([str(_llvm_tool("llvm-objcopy")), "--localize-hidden", str(image)],
                    f"{phase} failed: llvm-objcopy could not localize the C symbols of unit '{unit.name}'")
    _check_image(phase, unit, image, called, cc, target)
    return image


def link(result: CompileResult, extra_sources: Iterable = (), flags: Iterable[str] = ()) -> Path:
    cc = result.backend.cc
    sources = [*result.backend.extern_sources, *extra_sources]
    library = result.build_dir / f"{result.workload}.so"
    control = result.backend.images[result.backend.resources.control.name]
    with tempfile.TemporaryDirectory() as directory:
        objects = compile_sources(control.lowered.phase, control.unit,
                                  [cc, "-fPIC", "-O2", *flags, f"-I{RUNTIME_INCLUDE}", f"-I{result.build_dir}"],
                                  sources, Path(directory))
        run_command(
            [cc, "-shared", "-o", str(library), *objects, *result.backend.link_args(),
             f"-Wl,--defsym=epic_csd_program={result.workload}_program", "-lm"],
            f"linking {result.workload} into {display_path(library)} failed:")
    return library


HANDLER_INCLUDE_FLAGS = (f"-I{RUNTIME_INCLUDE}",)


def compile_shared(cc: str, sources: Iterable, library: Path, flags: Iterable[str] = (),
                   error: Callable[[str, str, Sequence[str]], EpicError] = _driver_error) -> Path:
    run_command([cc, "-shared", "-fPIC", "-O2", "-o", str(library), *map(str, sources), *flags],
                f"linking {display_path(library)} failed:", error=error)
    return library


def link_program(result: CompileResult, externs: set[str]) -> tuple[Path, Path]:
    library = link(result)
    if externs:
        missing = externs & _undefined_symbols(library)
        if missing:
            raise DriverError(f"linking {result.workload} failed: missing external definitions: {', '.join(sorted(missing))}")
    handler = result.backend.handler
    wrapper = compile_shared(result.backend.cc, [handler], handler.with_suffix(".so"), HANDLER_INCLUDE_FLAGS)
    # dlopen reuses live images by pathname, even after a rebuild.
    files = {p.name: p.read_bytes() for p in (handler, wrapper, library)}
    digest = hashlib.sha256()
    for name, data in files.items():
        digest.update(name.encode())
        digest.update(hashlib.sha256(data).digest())
    directory = result.build_dir.resolve() / ".programs" / digest.hexdigest()[:20]
    if not directory.exists():
        directory.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=directory.parent) as staging:
            for name, data in files.items():
                (Path(staging) / name).write_bytes(data)
            Path(staging).rename(directory)
    return directory / library.name, directory / wrapper.name


ON_NVME = "EPIC_NVME_NAMESPACE" in os.environ
HOST_LIBRARY = RUNTIME_BUILD_DIR / ("libepic_nvme.so" if ON_NVME else "libepic_rt.so")


def emit_object(phase: Phase, unit_name: str, ir: str, build_dir: Path,
                llvm_target: LlvmTarget | None = None, optimize_host: bool = False) -> Path:
    llvm_ir = build_dir / f"{unit_name}.ll"
    run_command([str(_llvm_tool("mlir-translate")), "--mlir-to-llvmir", "-o", str(llvm_ir)],
                f"{phase} failed: mlir-translate rejected the lowered module", input=ir)

    obj = build_dir / f"{unit_name}.o"
    llc = [str(_llvm_tool("llc", llvm_target)), "-filetype=obj", "-relocation-model=pic"]
    opt_flags = []
    if llvm_target is not None:
        llc.append(f"-mtriple={llvm_target.triple}")
        if llvm_target.features:
            features = f"-mattr={llvm_target.features}"
            opt_flags.append(features)
            llc.append(features)
        if llvm_target.abi:
            llc.append(f"-target-abi={llvm_target.abi}")
    elif optimize_host:
        # The module names no triple, without which opt knows no vector registers.
        opt_flags.append(f"-mtriple={platform.machine()}-unknown-linux-gnu")

    if llvm_target is not None or optimize_host:
        optimized = build_dir / f"{unit_name}.opt.ll"
        run_command([str(_llvm_tool("opt", llvm_target)), "-O3", *opt_flags, "-S", str(llvm_ir),
                     "-o", str(optimized)], f"{phase} failed: opt rejected the LLVM IR")
        llvm_ir = optimized
        llc.append("-O3")
    run_command([*llc, str(llvm_ir), "-o", str(obj)], f"{phase} failed: llc rejected the LLVM IR")
    return obj
