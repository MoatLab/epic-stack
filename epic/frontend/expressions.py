# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

import ast
from functools import partial
from typing import Any

import numpy as np

import epic
from ..arithmetic import ARITHMETIC, COMPARISONS
from ..errors import CompileError, locate_errors
from ..type_system import DTYPE_MAP
from .builtins import FUNCTIONS, METHODS, PYTHON_BUILTINS, Builtin, BuiltinCall
from .subscripts import whole_name
from .type_rules import list_literal_dtype, representable


EPIC_RESERVED_NAMES = frozenset({
    "epic", "const", "Optional", "List", "extern", "dynamic_dim",
    *DTYPE_MAP, *FUNCTIONS,
})


def check_reserved_name(name: str, node=None):
    if name in EPIC_RESERVED_NAMES:
        raise CompileError(
            f"'{name}' is a reserved Epic DSL keyword and cannot be used as a variable name", node)


def resolve_symbol(node: ast.AST, scope: dict, local=()) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name) and node.id not in local:
        return _member(scope, node.id, scope)
    if isinstance(node, ast.Attribute):
        return _member(resolve_symbol(node.value, scope, local), node.attr, scope)


def _member(owner, name, scope):
    if owner is None:
        return None
    if owner is epic.extern:
        value = scope.get(name)
        if not hasattr(value, '_epic_extern_decl'):
            raise CompileError(f"No external function named '{name}'")
        return value
    return owner.get(name) if isinstance(owner, dict) else getattr(owner, name, None)


def _resolve_call(call, stmt, bindings):
    node = stmt.node
    scope, local = bindings.globals, bindings.locals
    callee, args = call.func, call.args
    if isinstance(callee, ast.Name) and callee.id in local:
        raise CompileError(f"Cannot call local variable '{callee.id}' as a function")
    if isinstance(callee, ast.Attribute):
        owner = resolve_symbol(callee.value, scope, local)
        func = _member(owner, callee.attr, scope)
    else:
        func = resolve_symbol(callee, scope, local)

    if (decl := getattr(func, '_epic_extern_decl', None)) is not None:
        targets = None
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.Expr)) and node.value is call:
            targets = tuple(map(whole_name, stmt.targets))
        return decl.bind(call, targets)
    if func is None and isinstance(callee, ast.Attribute):
        base, attr = callee.value, callee.attr
        if owner is epic:
            raise CompileError(f"epic.{attr}() is not an Epic builtin")
        if isinstance(base, ast.Name) and base.id not in local and owner is None:
            raise CompileError(f"Undefined variable: {base.id}")
        func = METHODS.get(attr)
        if func is None:
            raise CompileError(f"Unknown tensor method: '.{attr}()'")
        args = [base, *args]
    elif func is None and isinstance(callee, ast.Name):
        func = PYTHON_BUILTINS.get(callee.id)
    if not isinstance(func, Builtin):
        raise CompileError(f"Undefined function: '{ast.unparse(callee)}'")
    return func.bind(call, args, stmt, bindings)


def fold_constant(node, const_params=None, *, operand=None):
    if operand is None:
        operand = partial(fold_constant, const_params=const_params)
    match node:
        case ast.Constant(value):
            pass
        case ast.Name(name):
            value = (const_params or {}).get(name)
        case ast.Attribute(ast.Name(name), "min" | "max" as attr):
            dtype = DTYPE_MAP.get(name)
            return getattr(dtype, attr) if dtype else None
        case ast.UnaryOp(ast.USub() | ast.UAdd(), arg):
            value = operand(arg)
            if value is not None and isinstance(node.op, ast.USub):
                return -value
        case ast.BinOp(left, op, right) if type(op) in ARITHMETIC:
            a, b = operand(left), operand(right)
            if a is None or b is None:
                return None
            try:
                value = ARITHMETIC[type(op)](a, b)
            except (ZeroDivisionError, OverflowError):
                return None
            if isinstance(value, np.generic):
                value = value.item()
        case _:
            return None
    return value if type(value) in (int, float) else None


def comparison(node, number):
    if any(type(op) not in COMPARISONS for op in node.ops):
        raise CompileError(f"'{ast.unparse(node)}': a comparison is one of == != < <= > >=", node)
    a = number(node.left)
    result = True
    for op, other in zip(node.ops, node.comparators):
        b = number(other)
        if a is None or b is None:
            return None
        dtype = list_literal_dtype((a, b))
        if not representable(a, dtype) or not representable(b, dtype):
            return None
        cast = dtype.numpy.type
        result &= COMPARISONS[type(op)](cast(a), cast(b))
        a = b
    return bool(result)


def normalize(node, stmt, bindings):
    match node:
        case ast.ListComp() | ast.DictComp() | ast.SetComp() | ast.GeneratorExp():
            raise CompileError(f"Unsupported Python construct: {type(node).__name__}", node)
        case ast.Call():
            with locate_errors(node):
                return _resolve_call(node, stmt, bindings)
        case ast.Subscript(ast.Attribute(value, "shape"), ast.Constant(axis), ast.Load()):
            return BuiltinCall("length", (value,), {"dim": axis})
        case ast.Attribute(value, "mT", ast.Load()):
            return BuiltinCall("transpose", (value,))
        case ast.Compare():
            with locate_errors(node):
                return comparison(node, bindings.number)
        case ast.UnaryOp(ast.Not(), arg):
            value = bindings.resolved(arg)
            return not value if type(value) is bool else None
        case ast.BoolOp(op, args):
            decisive = isinstance(op, ast.Or)
            for arg in args:
                value = bindings.resolved(arg)
                if type(value) is not bool:
                    return None
                if value is decisive:
                    return decisive
            return not decisive
    return fold_constant(node, bindings.signature.const_params, operand=bindings.number)


def bind_calls(node, stmt, bindings):
    if isinstance(node, ast.Name):
        if node.id in bindings.signature.const_params:
            bindings.expressions[node] = bindings.signature.const_params[node.id]
        elif isinstance(node.ctx, ast.Load) and node.id in bindings.locals:
            stmt.reads[node] = True
    elif isinstance(node, ast.Constant):
        if type(node.value) in (int, float, bool):
            bindings.expressions[node] = node.value
    elif isinstance(node, ast.IfExp):
        yield from bind_calls(node.test, stmt, bindings)
        test = bindings.resolved(node.test)
        if type(test) is bool:
            branch = node.body if test else node.orelse
            yield from bind_calls(branch, stmt, bindings)
            bindings.expressions[node] = bindings.resolved(branch)
        else:
            yield from bind_calls(node.body, stmt, bindings)
            yield from bind_calls(node.orelse, stmt, bindings)
    else:
        annotation = getattr(node, 'annotation', None)
        for child in ast.iter_child_nodes(node):
            if child is not annotation and isinstance(child, (ast.expr, ast.keyword, ast.withitem)):
                yield from bind_calls(child, stmt, bindings)
        if isinstance(node, ast.expr):
            expr = normalize(node, stmt, bindings)
            if expr is not None:
                bindings.expressions[node] = expr
            # Stores and shape queries need a binding, but no initialized elements.
            match node if expr is None else expr:
                case ast.Subscript(base, _, ast.Store()) if base in stmt.reads:
                    stmt.reads[base] = isinstance(stmt.node, ast.AugAssign)
                case BuiltinCall('length', (base,)) if base in stmt.reads:
                    stmt.reads[base] = False
                case _ if isinstance(node, ast.Call):
                    yield node, expr
