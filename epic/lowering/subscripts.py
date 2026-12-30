# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

from epic._mlir import ir
from epic._mlir.dialects import affine, arith, tensor
from epic._mlir.dialects._ods_common import _dispatch_mixed_values

from .mlir_types import value_type


def access(base, parts, selected, store=None):
    if not selected.is_tensor:
        return tensor.extract(base, parts) if store is None else tensor.insert(store, base, parts)
    offsets, sizes = zip(*(part if isinstance(part, tuple) else (part, 1) for part in parts))
    offsets, _, static_offsets = _dispatch_mixed_values(list(offsets))
    sizes, _, static_sizes = _dispatch_mixed_values(list(sizes))
    operands = offsets, sizes, [], static_offsets, static_sizes, [1] * base.type.rank
    if store is not None:
        return tensor.insert_slice(store, base, *operands)
    return tensor.extract_slice(value_type(selected), base, *operands)


def affine_op(op, results, *operands):
    dims = [ir.AffineDimExpr.get(pos) for pos in range(len(operands))]
    values = [arith.ConstantOp.create_index(x).result if isinstance(x, int) else x for x in operands]
    return op(ir.AffineMap.get(len(dims), 0, results(*dims)), values).result


def prefix_size(end, total):
    end = arith.maxsi(end, arith.ConstantOp.create_index(0))
    return affine_op(affine.AffineMinOp, lambda *bounds: bounds, end, total)


def clamp(start, total, size):
    start = affine_op(affine.AffineMinOp, lambda p, n, s: [p, n - s], start, total, size)
    return affine_op(affine.AffineMaxOp, lambda p: [p, ir.AffineConstantExpr.get(0)], start)
