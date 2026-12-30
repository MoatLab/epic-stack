# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

import ast
from math import isfinite
from typing import Sequence

import numpy as np

from ..arithmetic import BITWISE
from ..errors import CompileError
from ..type_system import EpicDataType, Signedness, bool_, f32, i32, i64, index_, is_sign_conflict
from .shapes import render_shape


def literal_dtype(value: bool | int | float) -> EpicDataType:
    if isinstance(value, bool):
        return bool_
    if isinstance(value, int):
        if not i64.min <= value <= i64.max:
            raise CompileError(
                f"Integer literal {value} does not fit i64")
        return i32 if i32.min <= value <= i32.max else i64
    return f32


def representable(literal: bool | int | float, dtype: EpicDataType) -> bool:
    if isinstance(literal, float) and not isfinite(literal):
        return False
    if dtype.is_float:
        fmt = np.finfo(dtype.numpy)
        # Overflow starts half an ulp above the largest finite value.
        return abs(literal) < 2**fmt.maxexp - 2**(fmt.maxexp - fmt.nmant - 2)
    if not isinstance(literal, int):
        return False
    if dtype is bool_:
        return literal in (0, 1)
    return dtype.min <= literal <= dtype.max


def list_literal_dtype(values: list) -> EpicDataType:
    return max((literal_dtype(v) for v in values), key=lambda dtype: (dtype.is_float, dtype.bitwidth))


def is_int_at_least(value: object, least: int) -> bool:
    return type(value) is int and value >= least


def mismatch(label, required, found):
    return CompileError(f"{label}\n  Required: {required}\n  Found:    {found}")


def check_tensor(value, required, label):
    if len(value.shape) != len(required.shape):
        raise mismatch(label, f"rank {len(required.shape)}, in {required.type}",
                       f"rank {len(value.shape)}, in {value.type}")
    if value.dtype.storage != required.dtype.storage:
        raise mismatch(label, f"element type {required.element_type}, in {required.type}",
                       f"element type {value.element_type}, in {value.type}")
    if is_sign_conflict(value.dtype.signedness, required.dtype.signedness):
        raise mismatch(label, f"element type {required.dtype}", f"element type {value.dtype}")
    for i, (size, expected) in enumerate(zip(value.shape, required.shape)):
        if size == expected:
            continue
        fixed, required_fixed = isinstance(size, int), isinstance(expected, int)
        if fixed and required_fixed:
            raise mismatch(label, f"dimension {i} of size {expected}, in {required.type}",
                           f"size {size}, in {value.type}")
        if not fixed and not required_fixed and size.name and expected.name:
            raise mismatch(label, f"dimension {i} of size '{expected}', in {required.type}",
                           f"dimension size '{size}', in {value.type}")
        raise mismatch(label, required.type, f"{value.type}, and the dimension sizes are not proven equal")


def check_conversion(value, dtype: EpicDataType, label: str, *, exact: bool) -> None:
    source, literal = value.dtype, value.python_value
    if literal is not None:
        if not representable(literal, dtype):
            raise CompileError(f"{label}: the literal {literal!r} does not fit {dtype.name}")
    elif source is index_ and dtype.is_integer:
        return
    elif is_sign_conflict(source.signedness, dtype.signedness) or (exact and source.storage != dtype.storage):
        raise CompileError(f"{label}: the value is {describe_dtype(source)}, not {dtype.name}")
    elif not dtype.is_float and (source.is_float or source.bitwidth > dtype.bitwidth):
        raise CompileError(f"{label}: a {source.name} value is not converted to the "
                           f"integer type {dtype.name} implicitly. Convert it with .to({dtype.name})")


def common_dtype(left, right, label: str) -> EpicDataType | None:
    a, b = left.dtype, right.dtype
    x, y = left.python_value, right.python_value
    if x is not None and y is not None:
        return list_literal_dtype((x, y)).storage
    if x is not None or y is not None:
        literal, typed = (x, b) if x is not None else (y, a)
        if not isinstance(literal, float) or typed.is_float:
            return typed
    if not (left.is_tensor or right.is_tensor) and index_ in (a, b):
        other = b if a is index_ else a
        if other.is_integer and other.bitwidth < index_.bitwidth:
            return index_
        if other is i64:
            return i64
    if a.storage != b.storage:
        return None
    if is_sign_conflict(a.signedness, b.signedness):
        raise CompileError(f"{label} has one signed and one unsigned operand: "
                           f"{describe_dtype(a)}, and {describe_dtype(b)}")
    return b if a.signedness is Signedness.SIGNLESS else a


def promote(left, right, op, label: str, expressions=()) -> EpicDataType:
    a, b = left.dtype, right.dtype

    def describe():
        if not expressions:
            return f"element types {a.name} and {b.name}"
        x, y = expressions
        return f"'{ast.unparse(x)}' of element type {a.name} with '{ast.unparse(y)}' of element type {b.name}"

    selecting = op in ('min', 'max', 'where')
    if op is ast.Pow and (left.is_tensor or right.is_tensor):
        raise CompileError(f"{label}: a tensor power takes an exponent fixed at compile "
                           "time, an integer literal or const parameter of at least 0")
    if op in BITWISE and (a.is_float or b.is_float):
        raise CompileError(f"{label}: a bitwise operator takes integer operands, got {describe()}")
    if dtype := common_dtype(left, right, label):
        return dtype
    if not left.is_tensor and not right.is_tensor:
        if not selecting and (a.is_float or b.is_float):
            return max((a, b), key=lambda d: (d.is_float, d.bitwidth))
    elif left.is_tensor != right.is_tensor and not selecting:
        tensor, scalar = (a, b) if left.is_tensor else (b, a)
        if tensor.is_float:
            return tensor
        if scalar.is_float:
            raise CompileError(f"{label} combines a tensor of element type {tensor.name} "
                               f"with the {scalar.name} scalar; an integer tensor does not "
                               f"take a float scalar")
    raise CompileError(f"{label} combines {describe()}; an operation takes one element type")


def describe_dtype(dtype: EpicDataType) -> str:
    if dtype.signedness is Signedness.SIGNLESS:
        return dtype.name
    return f"i{dtype.bitwidth} read as {dtype.signedness.value}"


def check_gather_indices(index_shape: Sequence, dtype: EpicDataType) -> None:
    if len(index_shape) != 1:
        raise CompileError(
            f"Gather index must be a rank-1 vector, got shape "
            f"{render_shape(index_shape)}.")
    if dtype is bool_:
        raise CompileError(
            "Cannot index a tensor with a mask")
    if dtype.is_float:
        raise CompileError(
            "Gather index must have an integer element type, got a "
            "floating-point one")
