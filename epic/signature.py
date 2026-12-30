# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

import inspect
import math
import os
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from .type_system import EpicTensorType, EpicType, List, flash, host, index_


@dataclass(frozen=True)
class FlashFile:
    key: int
    nbytes: int


@dataclass
class Signature:
    parameters: dict[str, EpicType | List]
    inputs: dict[str, EpicType]
    const_params: dict[str, int | float]
    declared_results: list[EpicType]
    groups: dict[str, tuple[str, ...]]
    symbolic_dim_params: frozenset[str]
    handles: frozenset[int] = frozenset()
    packed: bool = False
    index_args: set[str] = field(default_factory=set, init=False)
    updates: dict[str, int] = field(default_factory=dict, init=False)

    @cached_property
    def param_types(self):
        return self.inputs | dict.fromkeys(sorted(self.symbolic_dim_params), index_)

    @cached_property
    def optional_result(self) -> EpicTensorType | None:
        first = self.declared_results[0] if self.declared_results else None
        return first if isinstance(first, EpicTensorType) and first.is_optional else None

    @cached_property
    def mut_params(self) -> dict[str, int]:
        return {name: pos for pos, (name, epic_type) in enumerate(self.inputs.items())
                if isinstance(epic_type, EpicTensorType) and epic_type.mutable}

    @cached_property
    def python_signature(self):
        positional = [inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                      for name in self.parameters]
        keyword_only = [inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=None)
                        for name in sorted(self.symbolic_dim_params)]
        return inspect.Signature([*positional, *keyword_only])

    def bind(self, args, named, *, required=None, error=TypeError):
        given = self.python_signature.bind(*args, **named).arguments
        for name, members in self.groups.items():
            values = given.pop(name)
            if not isinstance(values, (list, tuple)) or len(values) != len(members):
                raise TypeError(f"'{name}' expects a list or tuple of length {len(members)}")
            given.update(zip(members, values))
        explicit = self.symbolic_dim_params.intersection(given)
        for name in explicit:
            size = np.asarray(given[name])
            if size.ndim or size.dtype.kind not in "iu" or not 0 <= size.item() < 2**63:
                raise TypeError(f"dimension '{name}' requires an integer in [0, 2^63)")
            given[name] = size.item()
        self._bind_inputs(given, explicit, required, error)
        return given

    def results(self, values):
        values = tuple(v[()] if isinstance(v, np.ndarray) and not v.ndim else v for v in values)
        if self.packed:
            data, indices, count = values
            past = np.arange(indices.shape[-1]) >= np.expand_dims(count, -1)
            if isinstance(data, np.ndarray):
                data = np.ma.masked_array(data, past)
            return data, np.ma.masked_array(indices, past), count
        if self.groups or len(values) > 1:
            return values
        return values[0] if values else None

    def _bind_inputs(self, given, explicit, required, error):
        def bind_axis(name, typ, axis, actual):
            size = typ.extent(axis, given, actual)
            if actual == size:
                return
            dim = typ.shape[axis]
            if typ.symbolic_axes.get(axis) in explicit:
                raise TypeError(f"'{name}' gives the dimension size '{dim}' as {actual}, "
                                f"and it is passed as {size}")
            raise error(f"dimension {axis} of '{name}' is {actual}, and its declared "
                        f"dimension size {dim} is {size} in this call")

        buffers = []
        for name, typ in self.inputs.items():
            value = given[name] = argument(name, typ, given[name])
            if isinstance(value, np.ndarray):
                if value.dtype != typ.dtype.numpy or value.ndim != len(typ.shape):
                    raise error(f"'{name}' is declared {typ} and is given {value.dtype} of shape {list(value.shape)}")
                for axis, actual in enumerate(value.shape):
                    bind_axis(name, typ, axis, actual)
            elif isinstance(typ, EpicTensorType) and typ.symbolic_axes and isinstance(
                    value, (FlashFile, bytes, bytearray, memoryview, str, os.PathLike)):
                buffers.append((name, typ, value))
        if required is None:
            required = self.symbolic_dim_params
        infer = not required.issubset(given)
        pending = []
        for name, typ, value in buffers:
            if not infer and given.keys().isdisjoint(typ.symbolic_axes.values()):
                continue
            if isinstance(value, FlashFile):
                nbytes = value.nbytes
            elif isinstance(value, (str, os.PathLike)):
                nbytes = os.path.getsize(value)
            else:
                nbytes = memoryview(value).nbytes
            count, remainder = divmod(nbytes, typ.static_bytes)
            if typ.location in (host, flash) and len(typ.symbolic_axes) == 1:
                if remainder:
                    raise error(f"'{name}' holds {nbytes} bytes, not a multiple of {typ.static_bytes}")
                axis, = typ.symbolic_axes
                bind_axis(name, typ, axis, count)
            elif not remainder:
                pending.append((typ.symbolic_axes.values(), count))
        _infer_buffer_sizes(pending, given)
        if missing := required.difference(given):
            raise error(f"cannot infer dimension size '{min(missing)}'; pass it by name")


def argument(name, typ, value):
    if isinstance(value, np.ndarray):
        return value
    if isinstance(typ, EpicTensorType):
        if not isinstance(value, (tuple, list)):
            return value
        if typ.mutable:
            raise TypeError(f"'{name}' requires an array or a key for .mut()")
    dtype = typ.dtype.numpy
    array = np.asarray(value)
    if array.dtype == dtype or (array.dtype.kind == "f" and dtype.kind != "f"):
        return array
    return np.asarray(value, dtype)


def _infer_buffer_sizes(buffers, sizes):
    while buffers:
        pending = []
        for symbols, count in buffers:
            unknown = [name for name in symbols if name not in sizes]
            if len(unknown) > 1:
                pending.append((symbols, count))
            elif unknown:
                stride = math.prod(sizes[name] for name in symbols if name in sizes)
                if stride and count % stride == 0:
                    sizes[unknown[0]] = count // stride
        if len(pending) == len(buffers):
            break
        buffers = pending
