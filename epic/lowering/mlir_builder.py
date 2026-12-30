# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

import ast
from functools import partial
from typing import Callable, NamedTuple

from epic._mlir import ir
from epic._mlir.dialects import arith, linalg, math, tensor
from epic._mlir.dialects.arith import CmpFPredicate as FP, CmpIPredicate as IP

from ..arithmetic import LIBM_FUNCTIONS, power_by_squaring
from ..type_system import EpicDataType, bool_, i64, index_
from .mlir_types import mlir_scalar_type


# Python's % takes the sign of the divisor; arith.remsi and arith.remf take the
# sign of the dividend.
def _floored_remainder(remainder: ir.Value, divisor: ir.Value) -> ir.Value:
    is_float = isinstance(remainder.type, ir.FloatType)
    zero = arith.constant(remainder.type, 0.0 if is_float else 0)
    if is_float:
        compare, add, ne, lt = arith.cmpf, arith.addf, FP.ONE, FP.OLT
    else:
        compare, add, ne, lt = arith.cmpi, arith.addi, IP.ne, IP.slt
    nonzero = compare(ne, remainder, zero)
    signs_differ = arith.xori(compare(lt, remainder, zero), compare(lt, divisor, zero))
    return arith.select(arith.andi(nonzero, signs_differ), add(remainder, divisor), remainder)


class Elementwise(NamedTuple):
    float_op: Callable | None
    signed: Callable | None
    unsigned: Callable | None = None

    def op_for(self, dtype: EpicDataType) -> Callable | None:
        if dtype.is_float:
            return self.float_op
        if dtype.is_unsigned or dtype is bool_:
            return self.unsigned or self.signed
        return self.signed


def _comparison(floating: FP, signed: IP, unsigned: IP) -> Elementwise:
    return Elementwise(partial(arith.cmpf, floating), partial(arith.cmpi, signed),
                       partial(arith.cmpi, unsigned))


ELEMENTWISE = {
    ast.Add: Elementwise(arith.addf, arith.addi),
    ast.Sub: Elementwise(arith.subf, arith.subi),
    ast.Mult: Elementwise(arith.mulf, arith.muli),
    ast.Div: Elementwise(arith.divf, arith.divsi, arith.divui),
    ast.FloorDiv: Elementwise(lambda a, b: math.floor(arith.divf(a, b)), arith.floordivsi, arith.divui),
    ast.Mod: Elementwise(lambda a, b: _floored_remainder(arith.remf(a, b), b),
                         lambda a, b: _floored_remainder(arith.remsi(a, b), b), arith.remui),
    ast.Pow: Elementwise(math.powf, None),
    ast.BitAnd: Elementwise(None, arith.andi),
    ast.BitOr: Elementwise(None, arith.ori),
    ast.BitXor: Elementwise(None, arith.xori),
    ast.LShift: Elementwise(None, arith.shli),
    ast.RShift: Elementwise(None, arith.shrsi, arith.shrui),
    'max': Elementwise(arith.maximumf, arith.maxsi, arith.maxui),
    'min': Elementwise(arith.minimumf, arith.minsi, arith.minui),
    ast.Lt: _comparison(FP.OLT, IP.slt, IP.ult),
    ast.Gt: _comparison(FP.OGT, IP.sgt, IP.ugt),
    ast.LtE: _comparison(FP.OLE, IP.sle, IP.ule),
    ast.GtE: _comparison(FP.OGE, IP.sge, IP.uge),
    ast.Eq: _comparison(FP.OEQ, IP.eq, IP.eq),
    ast.NotEq: _comparison(FP.UNE, IP.ne, IP.ne),
    ast.USub: Elementwise(arith.negf, lambda x: arith.subi(arith.constant(x.type, 0), x)),
    ast.Invert: Elementwise(None, lambda x: arith.xori(x, arith.constant(x.type, -1))),
    'abs': Elementwise(math.absf, math.absi),
    **{name: Elementwise(getattr(math, name), None) for name in LIBM_FUNCTIONS},
}


def constant(elem_type: ir.Type, value: bool | int | float) -> ir.Value:
    if isinstance(elem_type, ir.FloatType):
        return arith.constant(elem_type, float(value))
    value = int(value)
    return arith.constant(elem_type, value if value < 2**63 else value - 2**64)


def cast(value, source, dtype):
    target = mlir_scalar_type(dtype)
    if value.type == target:
        return value
    unsigned = source.is_unsigned or source is bool_
    if source is index_ and dtype.is_float:
        return cast(cast(value, source, i64), i64, dtype)
    if dtype is index_:
        op = arith.index_castui if unsigned else arith.index_cast
    elif source is index_:
        op = arith.index_castui if dtype.is_unsigned else arith.index_cast
    elif source.is_float and not dtype.is_float:
        op = arith.fptoui if dtype.is_unsigned else arith.fptosi
    elif not source.is_float and dtype.is_float:
        op = arith.uitofp if unsigned else arith.sitofp
    elif dtype.bitwidth < source.bitwidth:
        op = arith.truncf if source.is_float else arith.trunci
    elif source.is_float:
        op = arith.extf
    else:
        op = arith.extui if unsigned else arith.extsi
    return op(target, value)


def scalar(op, args):
    name, dtype = op.name, op.args[0].dtype
    if name == 'cast':
        return cast(args[0], dtype, op.result.dtype)
    if name == 'power':
        exponent = op.attrs['exponent']
        if exponent == 0:
            return constant(args[0].type, 1)
        return power_by_squaring(args[0], exponent, ELEMENTWISE[ast.Mult].op_for(dtype))
    fn = arith.select if name == 'where' else ELEMENTWISE[name].op_for(dtype)
    return fn(*args)


def elementwise(op, args, elem, sizes):
    result = op.result
    if not result.is_tensor:
        return scalar(op, args)
    if op.name == 'cast' and result.base is not None:
        return args[0]
    positions = [i for i, value in enumerate(op.args) if value.is_tensor]
    tensors = [args[i] for i in positions]
    shapes = [op.args[i].shape for i in positions]
    output = tensor.empty(sizes, elem)
    if all(shape == result.shape for shape in shapes):
        mapping = linalg.MapOp([output.type], tensors, output)
    else:
        rank = len(result.shape)

        def operand_map(shape):
            exprs = [ir.AffineDimExpr.get(i) if size == result.shape[i] else ir.AffineConstantExpr.get(0)
                     for i, size in enumerate(shape)]
            return ir.AffineMap.get(rank, 0, exprs)

        maps = [operand_map(shape) for shape in shapes] + [ir.AffineMap.get_identity(rank)]
        mapping = linalg.GenericOp([output.type], tensors, [output], maps, [linalg.IteratorType.parallel] * rank)

    block = mapping.regions[0].blocks.append(*(t.type.element_type for t in tensors), elem)
    with ir.InsertionPoint(block):
        operands = list(args)
        for pos, arg in zip(positions, block.arguments):
            operands[pos] = arg
        linalg.YieldOp([scalar(op, operands)])
    return mapping.results[0]
