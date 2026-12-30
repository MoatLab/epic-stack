# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

import ast
from math import prod

from ..arithmetic import COMPARISONS, LIBM_FUNCTIONS
from ..errors import CompileError
from ..type_system import bool_, f32, i32, i64, index_
from .ir import Value
from .shapes import (broadcast_shape, matmul_shape, reduced_axes,
                     render_shape, reshape_groups, transpose_perm)
from .type_rules import describe_dtype, is_int_at_least, promote


def convert_operands(builder, op, left, right, label, expressions=()):
    dtype = promote(left, right, op, label, expressions)
    return [builder.convert(v, dtype, label) for v in (left, right)]


def elementwise(builder, op, args, label):
    # Value operands have one type. In where(), the leading operand is the mask.
    dtype = args[-1].dtype
    numeric = ('abs', 'max', 'min', ast.Div, ast.FloorDiv, ast.Mod, ast.LShift, ast.RShift)
    if (op in LIBM_FUNCTIONS and not dtype.is_float) or (op in numeric and dtype is bool_):
        raise CompileError(f"{label} takes no operand of element type {describe_dtype(dtype)}")
    shapes = [v.shape for v in args if v.is_tensor]
    shape = tuple(broadcast_shape(shapes, label)) if shapes else None
    result = bool_ if op in COMPARISONS else dtype
    return builder.arithmetic(op, args, Value(result, shape))


def unary(builder, node):
    op = type(node.op)
    if op is ast.Not:
        value = builder.boolean(node.operand, 'not')
        op = ast.Invert
    else:
        value = builder.expr(node.operand)
    if op is ast.Invert and value.dtype.is_float:
        raise CompileError(f"'{ast.unparse(node)}': `~` inverts the bits of an integer or bool "
                           f"operand, and '{ast.unparse(node.operand)}' holds {value.dtype.name}")
    if op not in (ast.USub, ast.Invert):
        raise CompileError(f"Unsupported unary op: {op.__name__}")
    if op is ast.USub and value.dtype is bool_:
        return value
    return builder.arithmetic(op, [value], Value(value.dtype, value.shape))


def binary(builder, op, left, right, label, expressions=()):
    if op in (ast.Div, ast.FloorDiv, ast.Mod) and right.python_value == 0:
        raise CompileError(f"{label} divides by '{ast.unparse(expressions[1])}', which is 0 at compile time")
    if op is ast.MatMult:
        return call(builder, 'matmul', [left, right], {})
    if op is ast.Pow and is_int_at_least(exponent := right.python_value, 0):
        if exponent == 1 and left.is_tensor:
            return left
        return builder.arithmetic('power', [left], Value(left.dtype, left.shape), exponent=exponent)
    args = convert_operands(builder, op, left, right, label, expressions)
    if op is ast.Pow and not args[0].dtype.is_float:
        args = [builder.cast(v, f32) for v in args]
    return elementwise(builder, op, args, label)


def check_mask(name, mask):
    if not mask.is_tensor:
        raise CompileError(f"{name}() requires a tensor mask, got {mask.type}")
    if mask.dtype is not bool_:
        raise CompileError(f"{name}() mask must have i1 element type, got {mask.element_type}.")


def choose(builder, test, x, y, node=None):
    label = f"'{ast.unparse(node)}'" if node else "where()"
    if test.dtype is not bool_:
        subject = f"the test '{ast.unparse(node.test)}'" if node else "the mask"
        raise CompileError(f"{label}: {subject} holds {test.element_type}, not bool")
    values = convert_operands(builder, "where", x, y, label, (node.body, node.orelse) if node else ())
    if node is None and test.is_tensor and x.is_tensor and len(test.shape) < len(x.shape):
        if y.python_value != 0:
            raise CompileError("where() with a lower-rank mask requires a literal zero for y")
        if test.shape != x.shape[:len(test.shape)]:
            raise CompileError(f"where() mask {render_shape(test.shape)} must match the leading "
                               f"dimensions of {render_shape(x.shape)}")
        return builder.emit('where', [test, *values], Value(x.dtype, x.shape))
    return elementwise(builder, 'where', [test, *values], label)


def compact(builder, call, *, returning=False):
    args = [builder.expr(node) for node in call.args]
    mask, x = args[-1], args[0]
    check_mask(call.name, mask)
    results = []
    if call.name == 'compact':
        if not x.is_tensor:
            raise CompileError(f"compact() packs a tensor, got {x.type}")
        if not x.shape:
            raise CompileError("compact() packs along a dimension, and a scalar has none")
        if x.shape != mask.shape:
            raise CompileError(f"compact() mask {render_shape(mask.shape)} does not match "
                               f"the value {render_shape(x.shape)}")
        results.append(Value(x.dtype, x.shape))
    elif len(mask.shape) != 1:
        raise CompileError(f"nonzero() takes a vector mask, got shape {render_shape(mask.shape)}")
    if not returning and len(x.shape) > 1:
        raise CompileError("epic.compact bound to names packs a matrix, which has one count per row")
    results += [Value(i32.storage, x.shape), Value(i32.storage, x.shape[:-1] if returning else None)]
    return builder.emit(call.name, args, tuple(results))


def identity(op, dtype):
    if op == 'max':
        return float('-inf') if dtype.is_float else dtype.min
    if op == 'min':
        return float('inf') if dtype.is_float else dtype.max
    return 0


def num_elements(builder, sizes, dtype):
    static = prod(d for d in sizes if isinstance(d, int))
    dynamic = [d for d in sizes if not isinstance(d, int)]
    if not dynamic:
        return builder.literal(static, dtype)
    count, *factors = dynamic
    if static != 1:
        factors.append(builder.literal(static, index_))
    for size in factors:
        count = builder.arithmetic(ast.Mult, [count, size], Value(index_))
    return builder.cast(count, dtype)


def reduction(builder, op, x, axis=None, keepdims=False):
    if not x.is_tensor:
        raise CompileError(f"reduce() requires tensor input, got {x.type}")
    if x.dtype is bool_:
        raise CompileError(f"epic.{op}() reduces a tensor of floating-point or integer "
                           f"elements; this tensor holds {x.element_type}")
    if op == 'mean' and not x.dtype.is_float:
        raise CompileError(f"epic.mean() reduces a tensor of floating-point elements; this tensor holds "
                           f"{x.element_type}, and an integer mean has no specified rounding. Convert first: epic.mean(x.to(f32))")
    axes = reduced_axes(len(x.shape), axis)
    if keepdims:
        shape = tuple(1 if i in axes else d for i, d in enumerate(x.shape))
    else:
        shape = tuple(d for i, d in enumerate(x.shape) if i not in axes) or None
    kind = ast.Add if op in ('sum', 'mean') else op
    result = builder.emit('reduce', [x], Value(x.dtype, shape), kind=kind, axes=axes,
                          keepdims=keepdims, initial=identity(op, x.dtype))
    if op == 'mean':
        count = num_elements(builder, [x.shape[i] for i in axes], x.dtype)
        return builder.emit(ast.Div, [result, count], Value(x.dtype, shape))
    return result


def convolution(builder, x, weight, padding=0, stride=1):
    batch, height, width, channels = x.shape
    kh, kw, weight_channels, filters = weight.shape
    if not all(isinstance(d, int) for d in (batch, height, width, kh, kw, filters)):
        raise CompileError("Dynamic dimensions in conv2d are not supported")
    if channels != weight_channels:
        raise CompileError(f"conv2d() input has {channels} channels and the weight expects "
                           f"{weight_channels}: input {render_shape(x.shape)}, weight {render_shape(weight.shape)}")
    height, width = height + 2 * padding, width + 2 * padding
    if max(height, width) > i64.max:
        raise CompileError("conv2d() padded input dimensions must fit i64")
    if kh > height or kw > width:
        raise CompileError(f"conv2d() kernel [{kh}, {kw}] exceeds the padded input [{height}, {width}]")
    shape = (batch, (height - kh) // stride + 1, (width - kw) // stride + 1, filters)
    return builder.emit('conv2d', [x, weight], Value(x.dtype, shape), padding=padding, stride=stride)


def dimension(builder, name, value, minimum=0):
    if value.is_tensor:
        raise CompileError(f"{name}() takes a size, got the tensor {value.type}")
    if not value.dtype.is_integer:
        found = "a boolean" if value.dtype is bool_ else f"{value.type}."
        raise CompileError(f"{name}() size must be an integer, got {found}")
    size = builder.index(value).extent
    if isinstance(size, int) and size < minimum:
        required = "positive" if minimum else "nonnegative"
        raise CompileError(f"{name}() size must be {required}, got {size}.")
    return size


def call(builder, name, args, kw):
    x, *rest = args
    if name in ('matmul', 'conv2d', 'pooling') and not all(arg.is_tensor for arg in args):
        raise CompileError(f"{name}() takes tensors, got {', '.join(arg.type for arg in args)}")
    if name in ('conv2d', 'pooling'):
        for arg in args:
            if len(arg.shape) != 4:
                raise CompileError(f"{name}() takes tensors of rank 4, got {arg.type}")
    if name in ('matmul', 'conv2d'):
        x, weight = convert_operands(builder, name, x, rest[0], f"{name}()")
        if name == 'conv2d':
            return convolution(builder, x, weight, **kw)
        kind, shape = matmul_shape(x.shape, weight.shape)
        return builder.emit(name, [x, weight], Value(x.dtype, tuple(shape)), kind=kind)
    if name == 'pooling':
        if not all(isinstance(d, int) for d in x.shape):
            raise CompileError("Dynamic dimensions in pooling are not supported")
        if x.dtype.is_unsigned:
            raise CompileError(f"pooling() of an unsigned tensor ({x.dtype}): linalg.pooling_nhwc_max compares signed")
        window = kw.get('window', 2)
        b, h, w, c = x.shape
        if window > min(h, w):
            raise CompileError(f"pooling() window {window} exceeds the input [{h}, {w}]")
        return builder.emit(name, args, Value(x.dtype, (b, h // window, w // window, c)),
                            window=window, initial=identity('max', x.dtype))
    if name in ('min', 'max') and rest:
        return binary(builder, name, x, rest[0], f"{name}()")
    if name in ('mean', 'sum', 'min', 'max'):
        return reduction(builder, name, x, **kw)
    if name == 'where':
        return choose(builder, *args)
    if name == 'cast':
        return builder.cast(x, kw['dtype'])
    if name == 'length':
        if not x.is_tensor:
            raise CompileError(f"epic.length() requires a ranked tensor, got {x.type}")
        dim = kw.get('dim', 0)
        if type(dim) is not int or not 0 <= dim < len(x.shape):
            raise CompileError(f"the size of dimension {dim} of a tensor of rank {len(x.shape)} does not exist")
        size = x.shape[dim]
        return builder.literal(size, index_) if isinstance(size, int) else size
    if name == 'transpose':
        perm = transpose_perm(len(x.shape or ()))
        return builder.emit(name, args, x.view(tuple(x.shape[i] for i in perm)), perm=perm)
    if name in ('reshape', 'flatten'):
        if not x.is_tensor:
            raise CompileError(f"{name}() requires tensor input, got {x.type}")
        if name == 'flatten':
            if not all(isinstance(d, int) for d in x.shape):
                raise CompileError(f"flatten() on dynamic-sized tensors is not supported, got {render_shape(x.shape)}")
            shape = (prod(x.shape),) if x.shape else x.shape
        else:
            shape = tuple(dimension(builder, name, d) for d in rest)
        if shape == x.shape:
            return x
        groups = reshape_groups(x.shape, shape)
        return builder.emit('reshape', [x], x.view(shape), groups=groups)
    if name in ('ones', 'ones_like'):
        if name == 'ones':
            shape = (dimension(builder, name, x, minimum=1),)
        elif x.is_tensor:
            shape = x.shape
        else:
            raise CompileError(f"ones_like() requires a tensor template, got {x.type}")
        dtype = kw.get('dtype', x.dtype)
        return builder.emit('fill', [builder.literal(1, dtype)], Value(dtype, shape))
    if name == 'abs' and x.dtype.is_unsigned:
        return x
    return elementwise(builder, name, args, f"{name}()")
