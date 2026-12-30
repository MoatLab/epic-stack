# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

import ast
import ctypes
import functools
import operator

import numpy as np
from numpy.ma import nomask

from ..errors import SimulationError
from ..arithmetic import ARITHMETIC, BITWISE, COMPARISONS, LIBM_FUNCTIONS, power_by_squaring
from ..type_system import f32, f64, i32, i64

I32, INDEX, F32, F64 = (type_.numpy for type_ in (i32, i64, f32, f64))


class Value:
    def __init__(self, data, unwritten=nomask):
        self.data = np.asarray(data)
        self.unwritten = nomask
        if unwritten is not nomask and np.any(unwritten):
            self.unwritten = np.broadcast_to(unwritten, self.data.shape)

    def number(self, use):
        if self.data.ndim:
            raise SimulationError(f"a tensor of shape {list(self.data.shape)} is no {use}")
        return self.require_written(use).data.item()

    def __bool__(self):
        return self.number("condition")

    def __int__(self):
        return self.number("number")

    def require_written(self, use):
        if self.unwritten is not nomask and self.unwritten.any():
            raise SimulationError(f"the {use} depends on an element that was never written")
        return self

    def map(self, operation, on_unwritten=None):
        unwritten = nomask
        if self.unwritten is not nomask:
            unwritten = (on_unwritten or operation)(self.unwritten)
        return Value(operation(self.data), unwritten)

    def each(self, operation):
        return self.map(operation, np.copy)

    def cast(self, dtype):
        return self if self.data.dtype == dtype else self.each(lambda a: a.astype(dtype))

    def copy(self):
        return self.map(lambda array: array.copy())

    def __getitem__(self, index):
        return self.map(lambda array: array[index])

    def __setitem__(self, index, value):
        target = self.data[index]
        if value.data.ndim and value.data.shape != target.shape:
            raise SimulationError(f"a value of shape {list(value.data.shape)} does not fit "
                                  f"the shape {list(target.shape)}")
        self.data[index] = value.data
        if target.size == self.data.size and value.unwritten is nomask:
            self.unwritten = nomask
        elif self.unwritten is not nomask or value.unwritten is not nomask:
            if self.unwritten is nomask or not self.unwritten.flags.writeable:
                self.unwritten = np.broadcast_to(self.unwritten, self.data.shape).copy()
            self.unwritten[index] = value.unwritten

    def gather(self, indices):
        rows = indices.require_written("index").data
        size = len(self.data)
        outside = rows[(rows < 0) | (rows >= size)]
        if outside.size:
            raise SimulationError(f"index {outside[0]} is outside dimension 0 of size {size}")
        return self[rows]


def index_value(number):
    return Value(INDEX.type(number))


_LIBM = ctypes.CDLL("libm.so.6")


def _libm(name, arity=1):
    funcs = {F32: _LIBM[name + "f"], F64: _LIBM[name]}
    for dtype, function in funcs.items():
        function.restype = np.ctypeslib.as_ctypes_type(dtype)
        function.argtypes = [function.restype] * arity

    def apply(*arrays):
        dtype = arrays[0].dtype if arrays[0].dtype.kind == "f" else F32
        return np.vectorize(funcs.get(dtype, funcs[F32]), otypes=[dtype])(*arrays)
    return apply


def integer_power(value, exponent):
    if exponent == 0:
        return value.each(np.ones_like)
    return value.each(lambda x: power_by_squaring(x, exponent, operator.mul))


def elementwise(op, x, y=None):
    if y is None:
        return x.each(op)
    if x.data.dtype.kind == 'b' and op in (operator.add, operator.sub):
        op = operator.xor
    return Value(op(x.data, y.data), x.unwritten | y.unwritten)


def where(mask, x, y):
    if mask.data.ndim:
        rows = mask.data.shape + (1,) * (max(x.data.ndim, y.data.ndim) - mask.data.ndim)
        mask = mask.map(lambda array: array.reshape(rows))
    unwritten = mask.unwritten
    if unwritten is not nomask:
        unwritten = unwritten.copy()
    if x.unwritten is not nomask or y.unwritten is not nomask:
        unwritten = np.where(mask.data, x.unwritten, y.unwritten) | unwritten
    return Value(np.where(mask.data, x.data, y.data), unwritten)


def _matmul(left, right, kind=None):
    # A missing coefficient invalidates its output row or column.
    rows, columns = left.unwritten, right.unwritten
    if rows is not nomask:
        rows = rows.any(axis=-1, keepdims=right.data.ndim > 1)
    if columns is not nomask:
        columns = columns.any(axis=-2 if right.data.ndim > 1 else 0, keepdims=left.data.ndim > 1)
    return Value(left.data @ right.data, rows | columns)


def reduce(x, kind, axes, keepdims, initial):
    op = np.add if kind is ast.Add else ELEMENTWISE[kind]
    return x.map(lambda a: op.reduce(a, axis=axes, dtype=a.dtype, keepdims=keepdims, initial=initial),
                 lambda mask: mask.any(axis=axes, keepdims=keepdims))


ELEMENTWISE = {
    **ARITHMETIC, **BITWISE, **COMPARISONS,
    ast.USub: operator.neg, ast.Invert: operator.invert, ast.Pow: _libm("pow", 2),
    "abs": np.abs, "max": np.maximum, "min": np.minimum,
    **{name: _libm(name) for name in LIBM_FUNCTIONS},
}


def _compact(x, mask):
    order = np.argsort(~mask.data, axis=-1, kind="stable")
    count = mask.data.sum(axis=-1, dtype=I32)
    unused = np.arange(mask.data.shape[-1]) >= count[..., None]
    unwritten_rows = nomask
    if mask.unwritten is not nomask:
        unwritten_rows = mask.unwritten.any(axis=-1)
        unused |= unwritten_rows[..., None]
    indices = Value(order.astype(I32), unused)
    counts = Value(count, unwritten_rows)
    if x is None:
        return indices, counts
    sorted_data = np.take_along_axis(x.data, order, -1)
    if x.unwritten is not nomask:
        unused = unused | np.take_along_axis(x.unwritten, order, -1)
    return Value(sorted_data, unused), indices, counts


def _conv2d(x, weight, padding=0, stride=1):
    def windows(array):
        if padding:
            array = np.pad(array, ((0, 0), (padding, padding), (padding, padding), (0, 0)))
        patches = np.lib.stride_tricks.sliding_window_view(array, weight.data.shape[:2], axis=(1, 2))
        return patches[:, ::stride, ::stride]

    data = np.einsum("nabchw,hwcf->nabf", windows(x.data), weight.data)
    missing = nomask
    if x.unwritten is not nomask:
        missing = windows(x.unwritten).any(axis=(3, 4, 5))[..., None]
    if weight.unwritten is not nomask:
        missing = missing | weight.unwritten.any(axis=(0, 1, 2))
    return Value(data, missing)


def pooling(x, shape, window):
    batch, rows, cols, channels = shape

    def pool(array):
        full = array[:, :rows * window, :cols * window]
        blocks = full.reshape(batch, rows, window, cols, window, channels)
        return blocks.max(axis=(2, 4))
    return x.map(pool)


def tiles(x, rows):
    return (x.map(lambda array: array[at:at + rows].copy())
            for at in range(0, x.data.shape[0], rows))


OPERATIONS = {
    "compact": _compact, "nonzero": functools.partial(_compact, None),
    "reduce": reduce, "conv2d": _conv2d,
    "matmul": _matmul, "where": where, "power": integer_power,
    "transpose": lambda x, perm: x.map(lambda a: a.transpose(perm)),
}
