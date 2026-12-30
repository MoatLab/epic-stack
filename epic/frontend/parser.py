# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

import ast
import inspect

from ..errors import CompileError, locate_errors
from ..signature import Signature
from ..type_system import EpicTensorType, const
from . import expansion
from .annotations import PARAM, RESULT, check_dimension_names, read_parameters, read_results
from .bindings import Bindings
from .builder import Builder
from .expressions import check_reserved_name, fold_constant
from .ir import Program


def const_default(label: str, node: ast.AST | None, scope: dict) -> int | float:
    if node is None:
        raise CompileError(f"The {label} has no default")
    value = fold_constant(node, scope)
    if value is None:
        raise CompileError(
            f"The {label} has the default '{ast.unparse(node)}'; a const default is an "
            f"integer or a float literal")
    return value


def read_signature(tree: ast.FunctionDef, scope: dict) -> Signature:
    args = tree.args
    defaults = [None] * (len(args.args) - len(args.defaults)) + args.defaults
    types, constants = {}, {}
    for (arg, typ), default in zip(read_parameters(tree, PARAM, scope), defaults, strict=True):
        name = arg.arg
        check_reserved_name(name, arg)
        if typ is const:
            with locate_errors(arg):
                constants[name] = const_default(f"const parameter '{name}' of '{tree.name}'", default, scope)
        elif default is not None:
            raise CompileError(f"Parameter '{name}' of '{tree.name}' has a default value", arg)
        else:
            types[name] = typ
    results = read_results(tree, RESULT, scope, types, constants)
    inputs, results, groups = expansion.expand_lists(tree, types, results)
    dims = {d for t in (*inputs.values(), *results) if isinstance(t, EpicTensorType) for d in t.symbolic_axes.values()}
    check_dimension_names(dims, inputs.keys() | constants.keys() | groups.keys(), scope)
    return Signature(types, inputs, constants, results, groups, frozenset(dims))


def analyze(tree, scope, filename="<epic>") -> Program:
    with locate_errors(tree):
        signature = read_signature(tree, scope)
        bindings = Bindings(tree, scope, signature)
        body = Builder(bindings).build()
    return Program(tree.name, body, filename, signature, list(bindings.externs.values()))


def parse_function(func, scope=None) -> Program:
    func = inspect.unwrap(func)
    tree = expansion.function_ast(func)
    if scope is None:
        scope = func.__globals__
        if func.__closure__:
            scope = scope | inspect.getclosurevars(func).nonlocals
    return analyze(tree, scope, func.__code__.co_filename)
