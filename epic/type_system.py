# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

from dataclasses import dataclass, replace
from enum import Enum
from functools import cached_property
from math import prod
from typing import TypeAlias

import numpy as np

from .errors import CompileError


class Location(Enum):
    FLASH = "flash"
    SLM = "slm"
    HOST = "host"
    NPU = "npu"

    def __repr__(self) -> str:
        return self.value


flash = Location.FLASH
slm = Location.SLM
host = Location.HOST
npu = Location.NPU


class Signedness(Enum):
    SIGNED = "signed"
    UNSIGNED = "unsigned"
    SIGNLESS = "signless"


@dataclass(frozen=True, slots=True, eq=False)
class _AnnotationName:
    name: str

    def __repr__(self) -> str:
        return self.name


class _Optional(_AnnotationName):
    def __getitem__(self, inner):
        if not isinstance(inner, EpicTensorType):
            raise TypeError("Optional takes a tensor type")
        return replace(inner, is_optional=True)


const = _AnnotationName('const')
Optional = _Optional('Optional')


@dataclass(frozen=True, slots=True)
class List:
    element: 'EpicType'
    count: int

    def __class_getitem__(cls, spec):
        if not (isinstance(spec, tuple) and len(spec) == 2 and type(spec[1]) is int and spec[1] > 0):
            raise TypeError("Expected List[type, positive integer]")
        return cls(*spec)


class DynamicDimSymbol:
    __slots__ = ()


@dataclass(frozen=True)
class EpicDataType:
    shape = ()
    name: str
    bitwidth: int
    is_float: bool = False
    signedness: Signedness = Signedness.SIGNLESS

    def __getitem__(self, shape):
        return EpicTensorType(shape if isinstance(shape, tuple) else (shape,), self, None)

    @property
    def dtype(self) -> 'EpicDataType':
        return self

    def __repr__(self) -> str:
        return self.name

    def shape_for(self, sizes):
        return ()

    @property
    def is_integer(self) -> bool:
        return not self.is_float and self.bitwidth != 1

    @cached_property
    def numpy(self) -> np.dtype:
        if self.bitwidth == 1:
            return np.dtype(bool)
        kind = "f" if self.is_float else "u" if self.is_unsigned else "i"
        return np.dtype(f"{kind}{self.bitwidth // 8}")

    @property
    def c_name(self) -> str:
        if self.bitwidth == 1:
            return "bool"
        if self.is_float:
            return {16: "float16_t", 32: "float", 64: "double"}[self.bitwidth]
        return f"{'u' if self.is_unsigned else ''}int{self.bitwidth}_t"

    @property
    def storage(self) -> 'EpicDataType':
        return self if self.signedness is Signedness.SIGNLESS else _SIGNLESS[self.bitwidth]

    @property
    def is_unsigned(self) -> bool:
        return self.signedness is Signedness.UNSIGNED

    @cached_property
    def min(self) -> int:
        self._require_integer('min')
        return np.iinfo(self.numpy).min

    @cached_property
    def max(self) -> int:
        self._require_integer('max')
        return np.iinfo(self.numpy).max

    def _require_integer(self, attr: str) -> None:
        if not self.is_integer:
            raise CompileError(
                f"{self.name}.{attr} names a limit of an integer element "
                f"type; {self.name} is not one")


i8 = EpicDataType("i8", 8, signedness=Signedness.SIGNED)
i16 = EpicDataType("i16", 16, signedness=Signedness.SIGNED)
i32 = EpicDataType("i32", 32, signedness=Signedness.SIGNED)
i64 = EpicDataType("i64", 64, signedness=Signedness.SIGNED)
u8 = EpicDataType("u8", 8, signedness=Signedness.UNSIGNED)
u16 = EpicDataType("u16", 16, signedness=Signedness.UNSIGNED)
u32 = EpicDataType("u32", 32, signedness=Signedness.UNSIGNED)
u64 = EpicDataType("u64", 64, signedness=Signedness.UNSIGNED)
f16 = EpicDataType("f16", 16, is_float=True)
f32 = EpicDataType("f32", 32, is_float=True)
f64 = EpicDataType("f64", 64, is_float=True)
bool_ = EpicDataType("bool", 1)
index_ = EpicDataType("index", 64)
DTYPE_MAP = {dtype.name: dtype for dtype in (i8, i16, i32, i64, u8, u16, u32, u64, f16, f32, f64,
                                             bool_)}
_SIGNLESS = {width: EpicDataType(f"i{width}", width) for width in (8, 16, 32, 64)}


def is_sign_conflict(a: Signedness, b: Signedness) -> bool:
    return {a, b} == {Signedness.SIGNED, Signedness.UNSIGNED}


def static_size(name, axis, size):
    if size <= 0:
        raise CompileError(f"{name} in dimension {axis} is the dimension size {size}; "
                           "a dimension size is a positive integer.")
    return size


@dataclass(frozen=True)
class EpicTensorType:
    shape: 'tuple[int | SymbolicDim | str, ...]'
    dtype: EpicDataType
    location: Location | None = slm
    mutable: bool = False
    is_optional: bool = False

    @cached_property
    def symbolic_axes(self) -> dict[int, str]:
        return {axis: d.name for axis, d in enumerate(self.shape) if isinstance(d, SymbolicDim)}

    def extent(self, axis, sizes, actual=None):
        dim = self.shape[axis]
        if isinstance(dim, SymbolicDim):
            return sizes[dim.name] if actual is None else sizes.setdefault(dim.name, actual)
        if isinstance(dim, str):
            return static_size(dim, axis, sizes[dim])
        return dim

    def shape_for(self, sizes, actual=None):
        return tuple(self.extent(i, sizes, actual[i] if actual else None) for i in range(len(self.shape)))

    @cached_property
    def static_bytes(self) -> int:
        return self.dtype.numpy.itemsize * prod(d for d in self.shape if isinstance(d, int))

    def at(self, location: Location, /):
        if self.location is not None or self.mutable:
            raise TypeError("expected an unplaced tensor type")
        if not isinstance(location, Location):
            raise TypeError(f"{location!r} is not a memory location, expected flash, slm, host or npu")
        return replace(self, location=location)

    def mut(self):
        return replace(self, mutable=True)

    def __repr__(self) -> str:
        shape_str = str(list(self.shape)).replace("'", "")
        base = f"{self.dtype.name}{shape_str}"
        if self.location is not None:
            base += f".at({self.location.value})"
        if self.mutable:
            base += ".mut()"
        return base


EpicType: TypeAlias = EpicDataType | EpicTensorType


@dataclass(frozen=True, slots=True)
class SymbolicDim:
    name: str

    def __repr__(self) -> str:
        return self.name


__all__ = [
    'Location', 'flash', 'slm', 'host', 'npu',
    'EpicDataType',
    'i8', 'i16', 'i32', 'i64',
    'u8', 'u16', 'u32', 'u64',
    'f16', 'f32', 'f64',
    'EpicTensorType',
    'SymbolicDim',
    'const', 'Optional', 'List',
]
