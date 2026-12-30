# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

from itertools import zip_longest
from typing import Sequence

from ..errors import CompileError


def broadcast_shape(shapes: list, label: str) -> list:
    result = []
    for sizes in zip_longest(*shapes):
        dims = set(sizes) - {1}
        if None in dims or len(dims) > 1:
            break
        result.append(dims.pop() if dims else 1)
    else:
        return result
    raise CompileError(
        f"{label} combines tensors of shapes "
        f"{' and '.join(render_shape(shape) for shape in shapes)}, which do not "
        f"broadcast: the ranks differ, or in some dimension two dimension sizes "
        f"differ and neither is 1")


def render_dim(size) -> str:
    return str(size) if isinstance(size, int) else size.name or "?"


def render_shape(shape: Sequence) -> str:
    return "[" + ", ".join(map(render_dim, shape)) + "]"


def reduced_axes(rank: int, axis: int | None) -> tuple[int, ...]:
    if axis is None:
        return tuple(range(rank))
    if type(axis) is not int:
        raise CompileError(f"axis must be an integer literal, got {axis!r}")
    if not -rank <= axis < rank:
        raise CompileError(
            f"Reduction axis {axis} is out of range for an operand of rank "
            f"{rank}; the valid range is [{-rank}, {rank}).")
    return (axis % rank,)


def transpose_perm(rank: int) -> list:
    if rank < 2:
        raise CompileError(
            f"transpose() (also spelled `.mT`) requires a tensor of rank 2 or "
            f"more; got rank {rank}")
    return [*range(rank - 2), rank - 1, rank - 2]


def reshape_groups(source, target):
    if not source or not target:
        raise CompileError("reshape() to or from rank 0")
    label = f"reshape() of {render_shape(source)} to {render_shape(target)}"

    def grow(shape, end, size=1):
        if end == len(shape) or (size != 1 and not isinstance(shape[end], int)):
            raise CompileError(f"{label} changes the element count")
        size = shape[end] if size == 1 else size * shape[end]
        end += 1
        # A zero product absorbs the rest of this static run.
        while size == 0 and end < len(shape) and isinstance(shape[end], int):
            end += 1
        return size, end

    collapsed, inputs, outputs = [], [], []
    i = j = 0
    while i < len(source) and j < len(target):
        src_start, dst_start = i, j
        left, i = grow(source, i)
        right, j = grow(target, j)
        while left != right:
            # Extend the smaller positive product. Only a unit may join a dynamic axis.
            static = isinstance(left, int) and isinstance(right, int)
            if left == 1 or (static and (right == 0 or 0 < left < right)):
                left, i = grow(source, i, left)
            elif right == 1 or static:
                right, j = grow(target, j, right)
            else:
                raise CompileError(f"{label}: a run-time dimension size of the result must be "
                                   "the same dimension size of the operand")
        collapsed.append(left)
        inputs.append(list(range(src_start, i)))
        outputs.append(list(range(dst_start, j)))
    if any(size != 1 for size in [*source[i:], *target[j:]]):
        raise CompileError(f"{label} changes the element count")
    inputs[-1].extend(range(i, len(source)))
    outputs[-1].extend(range(j, len(target)))
    return collapsed, inputs, outputs


_MATMUL_KINDS = {(1, 2): "vecmat", (2, 1): "matvec", (2, 2): "matmul", (3, 3): "batch_matmul"}


def matmul_shape(lhs, rhs):
    def check_equal(i, j):
        if lhs[i] != rhs[j]:
            raise CompileError(
                f"matmul dimension mismatch: {render_shape(lhs)} @ {render_shape(rhs)}; "
                f"dimension {i} of the left operand has size {render_dim(lhs[i])} and "
                f"dimension {j} of the right operand has size {render_dim(rhs[j])}, which must be equal")

    kind = _MATMUL_KINDS.get((len(lhs), len(rhs)))
    if kind is None:
        raise CompileError(f"Unsupported matmul ranks: {len(lhs)}D @ {len(rhs)}D")
    if kind == "batch_matmul":
        check_equal(0, 0)
    # Contract the last left axis with the right matrix's row axis or the vector's only axis.
    axis = 0 if len(rhs) == 1 else len(rhs) - 2
    check_equal(len(lhs) - 1, axis)
    return kind, [*lhs[:-1], *rhs[axis + 1:]]
