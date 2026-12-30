# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

import ast
from dataclasses import dataclass
from functools import cache

from ..errors import CompileError
from ..type_system import i64, index_
from .ir import Value
from .shapes import render_shape
from .type_rules import check_gather_indices, check_tensor


def axes(node):
    parts = node.slice.elts if isinstance(node.slice, ast.Tuple) else (node.slice,)
    slices = [p for p in parts if isinstance(p, ast.Slice) and p.lower is p.upper is p.step is None]
    ellipses = sum(isinstance(p, ast.Constant) and p.value is Ellipsis for p in parts)
    if ellipses > 1:
        raise CompileError("A subscript takes at most one ellipsis", node)
    if len(slices) + ellipses == len(parts):
        return slices, True
    return parts, False


def whole_name(target):
    if isinstance(target, ast.Name):
        return target.id
    _, full = axes(target)
    return target.value.id if full else None


def window_size(builder, lower, upper):
    if isinstance(lower, int) and isinstance(upper, int):
        return upper - lower
    from epic._mlir import ir

    positions = {}

    @cache
    def affine(v):
        if isinstance(v, int):
            return ir.AffineConstantExpr.get(v)
        if v.literal is not None:
            return ir.AffineConstantExpr.get(v.literal)
        match builder.definitions.get(v):
            case 'cast', [x] if v.dtype in (index_, i64) and x.dtype.is_integer:
                return affine(x)
            case ast.Add, [a, b]:
                return affine(a) + affine(b)
            case ast.Sub, [a, b]:
                return affine(a) - affine(b)
            case ast.Mult, [a, b] if a.literal is not None or b.literal is not None:
                return affine(a) * affine(b)
        return ir.AffineDimExpr.get(positions.setdefault(v, len(positions)))

    with ir.Context(load_on_create_dialects=()):
        size = affine(upper) - affine(lower)
        size = ir.AffineExpr.simplify_affine_expr(size, len(positions), 0).maybe_downcast()
        if isinstance(size, ir.AffineConstantExpr):
            return size.value
        return next((v for v, pos in positions.items() if v.name in builder.signature.symbolic_dim_params
                     and size == ir.AffineDimExpr.get(pos)), None)


def window(builder, node, part, dim, total, rank):
    if part.step is not None and builder.bindings.number(part.step) != 1:
        raise CompileError(f"'{ast.unparse(node)}': a slice takes no step other than 1")
    if part.lower is None and part.upper is None:
        return 0, total
    prefix = isinstance(node.ctx, ast.Load) and node.slice is part and rank == 1 and part.lower is part.step is None
    start = 0 if part.lower is None else builder.index(builder.expr(part.lower)).extent
    # Only a vector prefix consumes the end at runtime. Other windows use it to prove a width.
    scope = builder if prefix else builder.child()
    end = total if part.upper is None else scope.index(scope.expr(part.upper)).extent
    if prefix and isinstance(end, Value) and end is not total:
        limit = builder.literal(total, index_) if isinstance(total, int) else total
        return 0, builder.arithmetic('prefix_size', [end, limit], Value(index_))
    size = total if start == 0 and end is total else window_size(scope, start, end)
    if size is None:
        raise CompileError(f"'{ast.unparse(node)}': the upper bound less the lower bound is neither a "
                           f"constant nor one named dimension size")
    known = [n for n in (start, size) if isinstance(n, int)]
    if any(n < 0 for n in known) or isinstance(total, int) and sum(known) > total:
        hi = ast.unparse(part.upper) if part.upper is not None else total
        lo = ast.unparse(part.lower) if part.lower is not None else 0
        raise CompileError(f"'{ast.unparse(node)}': the slice [{lo}, {hi}) "
                           f"does not lie within dimension {dim} of size {total}")
    if isinstance(start, Value):
        start = builder.emit('clamp', [start], Value(index_), total=total, size=size)
    return start, size


def gather(builder, base, index):
    check_gather_indices(index.shape, index.dtype)
    if index.dtype.is_unsigned:
        if index.dtype.bitwidth == 64:
            raise CompileError("the index vector of `t[v]` holds u64, and an index is a signed 64-bit count")
        index = builder.cast(index, i64)
    rows, = index.shape
    match builder.definitions.get(rows):
        case 'prefix_size', [_, limit]:
            rows = limit.extent
    return builder.emit("gather", [base, index], Value(base.dtype, (rows, *base.shape[1:])))


@dataclass(slots=True)
class Selection:
    source: Value
    selected: Value
    parts: tuple = ()

    def read(self, builder):
        if not self.parts:
            return self.selected
        return builder.arithmetic('read', [self.source], self.selected, parts=self.parts)

    def write(self, builder, node, value):
        base = self.source
        if base.dtype is value.dtype.storage:
            base = builder.cast(base, value.dtype)
        if not value.is_tensor:
            value = builder.convert(value, base.dtype, f"The store into '{ast.unparse(node)}'")
        result = Value(base.dtype, base.shape)
        if not self.parts:
            if value.is_tensor:
                check_tensor(value, base, f"The value assigned to '{node.value.id}'")
            return builder.emit('overwrite', [base, value], result)
        if not self.selected.is_tensor and value.is_tensor:
            raise CompileError(f"'{ast.unparse(node)}' selects one element, got {value.type}")
        if self.selected.is_tensor:
            if not value.is_tensor:
                name = node.value.id
                raise CompileError(f"'{ast.unparse(node)}' is a part of rank-{len(base.shape)} '{name}', "
                                   f"and the value is a scalar. Write one element, as `{name}[i, j] = e`, "
                                   f"or the whole, `{name}[...] = e`")
            check_tensor(value, self.selected, "The stored part")
        return builder.emit('write', [base, value], result, parts=self.parts)


def select(builder, node):
    base = builder.expr(node.value)
    writing = isinstance(node.ctx, ast.Store)
    parts, full = axes(node)
    if not base.is_tensor:
        raise CompileError(f"Cannot index a scalar of type {base.type} in '{ast.unparse(node)}'")
    rank = len(base.shape)
    if len(parts) > rank:
        raise CompileError(f"Too many indices: {len(parts)} for tensor of rank {rank}, got source type {base.type}")
    if full:
        return Selection(base, base)
    selections = []
    for dim, part in enumerate(parts):
        index = None if isinstance(part, ast.Slice) else builder.expr(part)
        if index is not None and index.is_tensor:
            if not writing and part is node.slice:
                return Selection(base, gather(builder, base, index))
            raise CompileError(f"Subscript index {dim} is a tensor of type {index.type}. An index vector reads only")
        total = base.shape[dim]
        if index is None:
            selections.append(window(builder, node, part, dim, total, rank))
        else:
            pos = index.literal
            if type(pos) is int and (pos < 0 or isinstance(total, int) and pos >= total):
                raise CompileError(f"index {pos} is outside dimension {dim} of {render_shape(base.shape)}")
            selections.append(builder.index(index))
    selections.extend((0, size) for size in base.shape[len(parts):])
    shape = tuple(part[1] for part in selections if isinstance(part, tuple))
    selected = base.view(shape) if shape else Value(base.dtype)
    return Selection(base, selected, tuple(selections))
