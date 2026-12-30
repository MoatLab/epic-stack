# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

import ast
import operator

import numpy as np


def power_by_squaring(base, exponent: int, multiply):
    result = None
    while exponent:
        if exponent & 1:
            result = base if result is None else multiply(result, base)
        exponent >>= 1
        if exponent:
            base = multiply(base, base)
    return result


def _divide(left, right):
    if np.asarray(left).dtype.kind == 'f' or np.asarray(right).dtype.kind == 'f':
        return left / right
    quotient, remainder = divmod(left, right)
    return quotient + ((remainder != 0) & ((left < 0) != (right < 0)))


def floor_divide(left, right):
    return np.floor(left / right) if np.result_type(left, right).kind == 'f' else left // right


LIBM_FUNCTIONS = ('exp', 'sqrt', 'log', 'sin', 'cos', 'tanh')

ARITHMETIC = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: _divide, ast.FloorDiv: floor_divide, ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

BITWISE = {
    ast.BitAnd: operator.and_, ast.BitOr: operator.or_, ast.BitXor: operator.xor,
    ast.LShift: operator.lshift, ast.RShift: operator.rshift,
}

COMPARISONS = {
    ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
    ast.Eq: operator.eq, ast.NotEq: operator.ne,
}
