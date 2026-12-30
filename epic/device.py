# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import ctypes
import dataclasses
import os
import threading
import weakref
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from typing import Callable

import numpy as np

from epic import _abi
from epic.driver import compilation, toolchain
from epic.errors import DeviceError
from epic.signature import FlashFile
from epic.type_system import DTYPE_MAP, f16

_libc = ctypes.CDLL(None)
_libc.free.argtypes = [ctypes.c_void_p]

_host_library: ctypes.CDLL | None = None
_host_lock = threading.Lock()

_CTYPES = {t.c_name: np.ctypeslib.as_ctypes_type(t.numpy) for t in DTYPE_MAP.values() if t is not f16}
_CTYPES.update({"EpicCsdFile": _abi.EpicCsdFile, "const void *": ctypes.c_void_p, "void *": ctypes.c_void_p})


def host_library(library: Path | None = None) -> ctypes.CDLL:
    global _host_library
    with _host_lock:
        if _host_library is None:
            path = library or toolchain.HOST_LIBRARY
            if not path.is_file():
                build = "make -C runtime nvme" if toolchain.ON_NVME else "./compiler/build.sh"
                raise DeviceError(f"missing {path}, run {build}")
            host = ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
            _abi.bind_host(host)
            if hasattr(host, "epic_host_flash_array"):
                _abi.bind_inproc(host)
            _host_library = host
        elif library is not None and library != Path(_host_library._name):
            raise DeviceError(f"this process holds {_host_library._name}; {library} would be a second device")
        return _host_library


NOT_SUBMITTED = -1


class CallEnded(DeviceError):
    """The call returned a nonzero EPIC_CALL_* status, whose reason is on
    stderr, or NOT_SUBMITTED when it was not submitted, its command failed or a
    result could not be read."""

    def __init__(self, program: str, status: int):
        super().__init__(program, status)
        self.program = program
        self.status = status

    def __str__(self) -> str:
        name = _STATUS_NAMES.get(self.status, "no EPIC_CALL_* status")
        return f"the call of {self.program} ended with status {self.status} ({name})"


_STATUS_NAMES = {number: name for name, number in vars(_abi).items() if name.startswith("EPIC_CALL_")}
_STATUS_NAMES[NOT_SUBMITTED] = "not submitted, failed or not read"


@dataclasses.dataclass(frozen=True)
class HandlerSlot:
    slot: str
    index: int
    location: str | None
    bytes: int | None
    persistent: bool
    element_type: str
    param: str | None
    unit_bytes: int
    submit: list[tuple[str, str]]
    finish: list[tuple[str, str]]
    prepare: list[tuple[str, str]]
    fields: list[tuple[str, str, int]]
    upload_space: str | None = None

    @property
    def dtype(self) -> np.dtype:
        dsl_names = {"i1": "bool", "index": "i64"}
        return DTYPE_MAP[dsl_names.get(self.element_type,
                                       self.element_type.replace("ui", "u"))].numpy

    def allocate(self, bound):
        return np.empty(getattr(bound, self.slot + "_shape", ()), self.dtype)


def _host_buffer(value) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return np.ascontiguousarray(value)
    return np.frombuffer(value, np.uint8)


class CompiledProgram:

    def __init__(self, device: Device, result: compilation.CompileResult):
        if result.library is None:
            raise DeviceError(f"{result.workload} has not been linked")
        self.device = device
        self.name = result.workload
        self.library = result.library
        self.signature = result.signature
        self.handler = result.handler_library.with_suffix(".c")
        slots = result.backend.call_record
        arguments = [HandlerSlot(**row) for row in slots["arguments"]]
        self.result_slots = [HandlerSlot(**row) for row in slots["results"]]
        self.parameters = arguments + self.result_slots
        self.input_slots = [row for row in arguments if row.prepare]
        required = self.signature.symbolic_dim_params.intersection(row.param for row in self.input_slots)
        self.bind_arguments = partial(self.signature.bind, required=required)
        host, self._fd = device._host()

        bindings = ctypes.CDLL(str(result.handler_library))

        def entry(name, *args, restype=ctypes.c_int):
            fn = getattr(bindings, f"epic_csd_{name}_{self.name}")
            fn.restype, fn.argtypes = restype, args
            return fn

        fd, index, call = ctypes.c_int, ctypes.c_uint16, ctypes.c_void_p
        self._new_call = entry("new_call", restype=call)
        self._submit = entry("submit", fd, index, call,
                             *(_CTYPES[t] for row in self.parameters for _, t in row.submit))
        outputs = [_CTYPES[t] for row in self.result_slots for _, t in row.finish]
        self._finish = entry("finish", fd, call, *outputs)
        fields = [(name, _CTYPES[t] * length if length else _CTYPES[t])
                  for row in self.parameters for name, t, length in row.fields]
        self._args = type(f"EpicCsdArgs_{self.name}", (ctypes.Structure,),
                          {"_fields_": fields or [("unused", ctypes.c_bool)]})
        pointer = ctypes.POINTER(self._args)
        self._prepare = entry("prepare", fd, pointer, *(_CTYPES[t] for row in self.input_slots for _, t in row.prepare))
        self._start_prepared = entry("start", fd, index, call, pointer)
        self._run = entry("run", fd, index, pointer, *outputs)

        self._program_index = host.epic_csd_load(self._fd, os.fsencode(self.library.resolve()))
        if self._program_index < 0:
            raise DeviceError(f"{self.name} does not load")
        weakref.finalize(self, host.epic_csd_unload, self._fd, self._program_index)

    def __call__(self, *args, **named):
        """Call the program with its DSL arguments. A .ref result returns a device key."""
        given = self.bind_arguments(args, named)
        with ExitStack() as uploads:
            _, values = self.invoke_bound(given, uploads)
        return self.signature.results(values)

    def invoke_bound(self, given, uploads, pending=None):
        bound = self._args()
        argv = []
        for row in self.input_slots:
            argv.extend(self._bind(row, given[row.param], uploads))
        if status := self._prepare(self._fd, ctypes.byref(bound), *argv):
            raise CallEnded(self.name, status)

        values, buffers = [], []
        for row in self.result_slots:
            if row.persistent:
                values.append(None)
                continue
            array = row.allocate(bound)
            values.append(array)
            buffers.extend((array.ctypes.data_as(ctypes.c_void_p), array.nbytes))

        if pending is not None:
            pending.callback(self._start(self._start_prepared, [ctypes.byref(bound)], buffers))
        elif status := self._run(self._fd, self._program_index, ctypes.byref(bound), *buffers):
            raise CallEnded(self.name, status)
        for i, row in enumerate(self.result_slots):
            if row.persistent:
                values[i] = getattr(bound, row.slot + "_key")
        return bound, values

    def stage_input(self, row, value, resources):
        if row.bytes is not None and memoryview(value).nbytes < row.bytes:
            raise ValueError(f"{self.name}: '{row.param}' requires at least {row.bytes} bytes")
        if row.location == "flash":
            array = np.ascontiguousarray(value)
            key = self.device._library.epic_host_flash_array(array.ctypes.data, array.nbytes)
            if not key:
                raise DeviceError(f"failed to stage '{row.param}' in flash")
            resources.callback(self.device.release_file, key)
            return FlashFile(key, array.nbytes)
        key = self.device.upload(value, space=getattr(_abi, row.upload_space))
        resources.callback(self.device.release, key)
        return key

    def _bind(self, row, value, uploads=None):
        role, ctype = (row.prepare if uploads is not None else row.submit)[0]
        if role == "file":
            if isinstance(value, FlashFile):
                return [_abi.EpicCsdFile(None, value.key, value.nbytes)]
            return [_abi.EpicCsdFile(os.fsencode(value))]
        if role == "scalar":
            scalar = np.asarray(value, dtype=row.dtype)
            if scalar.ndim:
                raise TypeError(f"'{row.param}' requires a scalar")
            return [_CTYPES[ctype].from_buffer_copy(scalar)]
        if role == "key":
            if row.location == "flash" and isinstance(value, FlashFile):
                return [value.key]
            if isinstance(value, (bool, np.bool_)):
                raise TypeError(f"'{row.param}' requires a device key, got a boolean")
            if uploads is None or isinstance(value, (int, np.integer)):
                return [_CTYPES[ctype](value)]
            return [self.stage_input(row, value, uploads)]
        buffer = _host_buffer(value)
        return [buffer.ctypes.data_as(ctypes.c_void_p), buffer.nbytes]

    def submit(self, *args) -> Callable[[], None]:
        """Pass one value per slot, including output buffers and keys for persistent results.
        Scalars are numbers. Input buffers are consumed before submit returns.
        Keep writable output buffers available until the returned wait function completes.
        """
        if len(args) != len(self.parameters):
            names = ", ".join(row.slot for row in self.parameters)
            raise TypeError(
                f"{self.name} takes {len(self.parameters)} values ({names}) "
                f"and {len(args)} were given")
        argv, finish_argv = [], []
        for row, given in zip(self.parameters, args):
            if row.finish:
                nbytes = memoryview(given).nbytes
                if row.bytes is not None and nbytes < row.bytes:
                    raise ValueError(f"{self.name}: '{row.slot}' requires at least {row.bytes} bytes")
                finish_argv.extend(((ctypes.c_char * nbytes).from_buffer(given), nbytes))
            else:
                argv.extend(self._bind(row, given))

        return self._start(self._submit, argv, finish_argv)

    def _start(self, submit, argv, finish_argv):
        call = self._new_call()
        if call is None:
            raise MemoryError(f"no memory for a call of {self.name}")

        if submit(self._fd, self._program_index, call, *argv) != 0:
            _libc.free(call)
            raise CallEnded(self.name, NOT_SUBMITTED)

        def wait() -> None:
            nonlocal call
            if call is None:
                raise DeviceError(f"already waited for this call of {self.name}")
            pending, call = call, None
            try:
                status = self._finish(self._fd, pending, *finish_argv)
            finally:
                _libc.free(pending)
            if status != 0:
                raise CallEnded(self.name, status)

        return wait


class Device:
    def __init__(self, *, _runtime: Path | None = None):
        self._library = host_library(_runtime)

    def _host(self) -> tuple[ctypes.CDLL, int]:
        return self._library, self._library.epic_host_csd_fd()

    def call_stats(self) -> dict[str, int]:
        """Read and reset the device counters accumulated across completed calls."""
        library, fd = self._host()
        stats = np.zeros((), _abi.ProgCallStats)
        if library.epic_csd_read_stats(fd, stats.ctypes.data):
            raise DeviceError("could not read program counters")
        return dict(zip(stats.dtype.names, stats.item()))

    def upload(self, data, *, space: int = _abi.EPIC_MEMORY_SLM) -> int:
        """Create a device object that persists until release(). Defaults to SLM."""
        library, fd = self._host()
        buffer = _host_buffer(data)
        key = library.epic_csd_upload(fd, space, buffer.ctypes.data, buffer.nbytes)
        if not key:
            raise DeviceError(f"cannot upload {buffer.nbytes} bytes to device memory")
        return key

    def read(self, key: int) -> bytearray:
        library, fd = self._host()
        nbytes = library.epic_csd_read(fd, key, None, 0)
        if nbytes < 0:
            raise DeviceError(f"the device holds no object under key {key}")
        data = bytearray(nbytes)
        if nbytes:
            self.read_into(key, data)
        return data

    def read_into(self, key: int, out) -> None:
        """Read an entire object into an exactly sized, writable contiguous buffer."""
        library, fd = self._host()
        size = memoryview(out).nbytes
        buffer = (ctypes.c_char * size).from_buffer(out)
        if library.epic_csd_read(fd, key, buffer, size) != size:
            raise DeviceError(f"cannot read exactly {size} bytes under key {key}")

    def release(self, key: int) -> None:
        library, fd = self._host()
        library.epic_csd_release(fd, key)

    def register_file(self, path: str | os.PathLike) -> FlashFile:
        """Bind a file for repeated calls without reopening its path."""
        library, fd = self._host()
        nbytes = ctypes.c_uint64()
        key = library.epic_csd_bind_file(fd, os.fsencode(path), ctypes.byref(nbytes))
        if key == 0:
            raise DeviceError(f"the device does not take the file '{path}'; stderr names why")
        return FlashFile(key, nbytes.value)

    def release_file(self, file: str | os.PathLike | FlashFile | int) -> None:
        """Release a shared flash binding after the last call using it has finished."""
        library, fd = self._host()
        if isinstance(file, FlashFile):
            file = file.key
        if isinstance(file, (int, np.integer)):
            status = library.epic_csd_release_file(fd, file)
        else:
            status = library.epic_csd_unbind_file(fd, os.fsencode(file))
        if status:
            raise DeviceError(f"cannot release flash binding for {file}")

    def new_key(self) -> int:
        """A key naming no object, for a persistent result."""
        return self._library.epic_csd_new_key()

    def load(self, result: compilation.CompileResult) -> CompiledProgram:
        return CompiledProgram(self, result)
