# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Sequence

from ..signature import Signature
from ..type_system import EpicDataType, bool_

if TYPE_CHECKING:
    from .extern import ExternDecl


@dataclass(eq=False, slots=True)
class Value:
    dtype: EpicDataType
    shape: tuple[int | Value, ...] | None = None
    literal: int | float | bool | None = None
    name: str | None = None
    at_dispatch: bool = False
    weak: bool = False
    base: Value | None = None

    @property
    def buffer(self):
        return self.base or self

    def view(self, shape):
        return Value(self.dtype, shape, base=self.buffer)

    def shares_buffer(self, other):
        return self.is_tensor and isinstance(other, Value) and self.buffer is other.buffer

    @property
    def is_tensor(self):
        return self.shape is not None

    @property
    def python_value(self):
        return self.literal if self.weak else None

    @property
    def extent(self):
        return self if self.literal is None else self.literal

    def same_storage_type(self, other):
        def shape(value):
            if value.is_tensor:
                return tuple(d if isinstance(d, int) else None for d in value.shape)
        return self.dtype.storage == other.dtype.storage and shape(self) == shape(other)

    @property
    def element_type(self):
        return "i1" if self.dtype is bool_ else self.dtype.storage.name

    @property
    def type(self):
        if not self.is_tensor:
            return self.element_type
        dims = "".join(f"{d if isinstance(d, int) else '?'}x" for d in self.shape)
        return f"tensor<{dims}{self.element_type}>"

    def __repr__(self):
        return self.name or self.type


@dataclass(slots=True)
class Operation:
    name: str | type
    args: tuple[Value, ...]
    results: tuple[Value, ...]
    attrs: dict
    line: int
    release: list[Value] = field(default_factory=list)

    @property
    def result(self):
        result, = self.results
        return result


@dataclass(slots=True, eq=False)
class Block:
    args: tuple[Value, ...]
    ops: list[Operation] = field(default_factory=list)
    results: tuple[Value, ...] = ()
    return_line: int | None = None
    release: list[Value] = field(default_factory=list)

    def last_uses(self):
        defined = set(self.args)
        uses, captures = {}, {}
        for op in self.ops:
            defined.update(op.results)
            for value in (*op.results, *op.args):
                uses[value] = op
            for region in op.attrs.values():
                if isinstance(region, Block):
                    if region not in captures:
                        captures[region] = region.last_uses()
                    uses.update(dict.fromkeys(captures[region], op))
        # A yielded tensor belongs to its caller after the block exits.
        uses.update(dict.fromkeys(self.results, self))
        for value in defined:
            if value.is_tensor:
                uses.get(value, self).release.append(value)
        return uses.keys() - defined


@dataclass
class Program:
    name: str
    body: Block
    filename: str
    signature: Signature
    extern_decls: list[ExternDecl]
    sources: Sequence[Path] = ()
    cc: str = "cc"
    _cache: dict = field(default_factory=dict, init=False, repr=False, compare=False)
    _cache_lock: Lock = field(default_factory=Lock, init=False, repr=False, compare=False)

    @cached_property
    def results(self):
        # Writebacks to .mut() parameters follow the user's return values.
        values = self.body.results
        return values[:len(values) - len(self.signature.updates)]

    def cached(self, build):
        with self._cache_lock:
            if build not in self._cache:
                self._cache[build] = build(self)
            return self._cache[build]


class Interpreter:
    def __init__(self):
        self.values = {}

    def operand(self, value):
        if value.literal is not None and value not in self.values:
            self.values[value] = self.constant(value)
        return self.values[value]

    def size(self, dim):
        return self.operand(dim) if isinstance(dim, Value) else dim

    def shape(self, value):
        return tuple(map(self.size, value.shape or ()))

    def parts(self, parts):
        return [tuple(map(self.size, p)) if isinstance(p, tuple) else self.operand(p) for p in parts]

    def run(self, block, args=()):
        self.values.update(zip(block.args, args, strict=True))
        for op in block.ops:
            self.line = op.line
            operands = tuple(map(self.operand, op.args))
            results = self.run(op.attrs['body'], operands) if op.name == 'call' else self.execute(op, operands)
            if isinstance(results, tuple):
                self.values.update(zip(op.results, results, strict=True))
            elif op.results:
                self.values[op.result] = results
            del operands, results
            for value in op.release:
                del self.values[value]
        results = tuple(map(self.operand, block.results))
        for value in block.release:
            del self.values[value]
        return results
