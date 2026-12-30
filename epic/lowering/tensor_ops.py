# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

from epic._mlir import ir
from epic._mlir.dialects import epic, linalg, tensor

from ..type_system import i32
from .mlir_builder import ELEMENTWISE, constant
from .mlir_types import mlir_scalar_type, tensor_type


def filled(sizes, elem, value):
    return linalg.fill(constant(elem, value), outs=[tensor.empty(sizes, elem)])


def reduce(op, source, shape, sizes, kind, axes, keepdims, initial):
    rank, elem = len(shape), source.type.element_type
    reduced = [d for i, d in enumerate(shape) if i not in axes]
    init = filled(reduced, elem, initial)
    reducer = ELEMENTWISE[kind].op_for(op.result.dtype)

    @linalg.reduce([init.type], inputs=[source], inits=[init], dimensions=axes)
    def result(lhs: elem, rhs: elem):
        return reducer(lhs, rhs)

    if not op.result.is_tensor:
        return tensor.extract(result, [])
    if not keepdims:
        return result
    if not reduced:
        return expand(result, [], sizes)
    groups = [[i] for i in range(rank)]
    start = max(0, axes[0] - 1)
    groups[start:start + 2] = [[start, start + 1]]
    return expand(result, groups, sizes)


def expand(source, groups, sizes):
    typ = tensor_type(sizes, source.type.element_type, source.type.encoding)
    dynamic = [d for d in sizes if not isinstance(d, int)]
    return tensor.expand_shape(typ, source, groups, dynamic, list(typ.shape))


def reshape(source, sizes, groups):
    merged, inputs, outputs = groups
    if len(merged) < source.type.rank:
        typ = tensor_type(merged, source.type.element_type, source.type.encoding)
        source = tensor.collapse_shape(typ, source, inputs)
    return expand(source, outputs, sizes) if len(merged) < len(sizes) else source


def conv2d(source, weight, sizes, padding, stride):
    elem = source.type.element_type
    if padding:
        pad = [0, padding, padding, 0]
        shape = [d + 2 * p for d, p in zip(source.type.shape, pad)]
        source = tensor.pad(tensor_type(shape, elem), source, [], [], pad, pad)
        block = source.owner.regions[0].blocks.append(*[ir.IndexType.get()] * 4)
        with ir.InsertionPoint(block):
            tensor.YieldOp(constant(elem, 0))
    return linalg.conv_2d_nhwc_hwcf(source, weight, outs=[filled(sizes, elem, 0)],
                                   strides=[stride, stride], dilations=[1, 1])


def compact(op, args, sizes):
    index_type = mlir_scalar_type(i32)
    values = tensor.empty(sizes, args[0].type.element_type) if op.name == 'compact' else None
    indices = tensor.empty(sizes, index_type)
    count = tensor.empty(sizes[:-1], index_type)
    inputs = list(reversed(args))
    outputs = [v.type for v in (values, indices, count) if v is not None]
    packed = epic.CompactOp(outputs, inputs, indices, count, values_init=values)
    block = packed.regions[0].blocks.append(*(v.type.element_type for v in inputs))
    with ir.InsertionPoint(block):
        epic.YieldOp(list(block.arguments))
    results = list(packed.results)
    if not op.results[-1].is_tensor:
        results[-1] = tensor.extract(results[-1], [])
    return tuple(results)
