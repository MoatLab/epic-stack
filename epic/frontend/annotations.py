# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

import ast
from typing import NamedTuple

from ..errors import CompileError, locate_errors
from ..type_system import (DTYPE_MAP, DynamicDimSymbol, EpicDataType, EpicTensorType, List, Location,
                          Optional, SymbolicDim, const, f16, slm, static_size)

_TYPES = {**DTYPE_MAP, **{loc.value: loc for loc in Location}, "const": const, "List": List, "Optional": Optional}


def annotation_error(label: str, annotation: ast.AST | None, reason: str) -> CompileError:
    text = ast.unparse(annotation) if annotation else ""
    return CompileError(f"{label} is annotated {text}: {reason}")


class AnnotationSite(NamedTuple):
    accepted_forms: str
    allowed_locations: tuple
    location_rule: str | None = None
    allows_optional: bool = False
    takes_const: bool = False


PARAM = AnnotationSite("a parameter is a shaped type such as f32[8].at(slm), a dtype name, or const",
                       tuple(Location), "it is a tensor with no .at()", takes_const=True)
EXTERN_PARAM = PARAM._replace(allowed_locations=(None, slm), location_rule=None)
RESULT = AnnotationSite(
    "a result is a shaped type such as f32[8], a dtype name, or None", (None,),
    "a result carries no location; results are delivered through SLM", allows_optional=True)
EXTERN_RESULT = RESULT._replace(allows_optional=False)
LOCAL = AnnotationSite("a local declaration is a shaped type such as f32[8], or a dtype name", (None,))


def is_none_literal(node: ast.AST | None) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


def positional_parameters(tree):
    args = tree.args
    for form, present in (("positional-only parameters", args.posonlyargs),
                          ("keyword-only parameters", args.kwonlyargs),
                          ("*args", args.vararg), ("**kwargs", args.kwarg)):
        if present:
            raise CompileError(
                f"'{tree.name}' declares {form}; a program's parameters are positional", tree)
    return args.args


def _quoted_size(name, axis, label, scope, params, constants):
    if params is None:
        raise CompileError(f"'{name}' is a quoted dimension size in dimension {axis}")
    prefix = f"{label} names '{name}' as the size of dimension {axis}"
    if isinstance(scope.get(name), DynamicDimSymbol):
        if name in constants:
            raise CompileError(f"{prefix}, but '{name}' is both an integer const parameter and an epic.dynamic_dim() symbol")
        raise CompileError(f"{prefix}, but '{name}' is an epic.dynamic_dim() symbol, not an integer const parameter")
    if name in constants:
        value = constants[name]
        if value is const or type(value) is int:
            return value
        raise CompileError(f"{prefix}, but '{name}' has the value {value!r}; a dimension size is an integer")
    if name in params:
        kind = "tensor" if isinstance(params[name], (EpicTensorType, List)) else "runtime scalar"
        raise CompileError(f"{prefix}, but '{name}' is a {kind} parameter")
    raise CompileError(f"{prefix}, which is not an integer const parameter of the function; "
                       f"integer const parameters are {sorted(constants)}")


def read_annotation(node, site, label, scope, *, params=None, constants=None, scalar_dims=()):
    constants = constants or {}

    def dimension(size, axis):
        name = size
        if isinstance(size, str):
            size = _quoted_size(name, axis, label, scope, params, constants)
            if size is const:  # An extern's const value is supplied by the call.
                return name
        elif isinstance(size, SymbolicDim):
            name = size.name
            if name in scalar_dims or isinstance(scope.get(name), DynamicDimSymbol):
                return size
            size = constants.get(name) if site is LOCAL else None
            if type(size) is not int:
                raise CompileError(f"'{name}' in dimension position is not a symbolic dimension. "
                                   "Use epic.dynamic_dim() to create symbolic dimensions.")
        elif type(size) is not int:
            raise CompileError(f"{size!r} in dimension {axis} is a {type(size).__name__}; "
                               "a dimension size is an integer.")
        return static_size(name, axis, size)

    def read(expr):
        match expr:
            case ast.Name(name):
                return _TYPES[name] if name in _TYPES else SymbolicDim(name)
            case ast.Constant(value):
                return value
            case ast.Tuple(items):
                return tuple(map(read, items))
            case ast.Subscript(ast.Name(name), spec):
                if name in DTYPE_MAP:
                    axes = spec.elts if isinstance(spec, ast.Tuple) else (spec,)
                    return DTYPE_MAP[name][tuple(dimension(read(d), i) for i, d in enumerate(axes))]
                if name in ("List", "Optional"):
                    return _TYPES[name][read(spec)]
                raise TypeError(f"'{name}' is not an element type")
            case ast.Call(ast.Attribute(base, method), args, []):
                if method not in ("at", "mut"):
                    raise TypeError(f".{method}() is not a type method, use .at(location) or .mut()")
                return getattr(read(base), method)(*map(read, args))
            case ast.Call(ast.Name(name), args) if name in DTYPE_MAP:
                dims = ', '.join(map(ast.unparse, args))
                raise TypeError(f"a shape is written in brackets, as {name}[{dims}]")
            case _:
                raise TypeError(site.accepted_forms)

    try:
        value = read(node)
    except (TypeError, AttributeError) as exc:
        raise annotation_error(label, node, str(exc)) from None
    if value is const and site.takes_const:
        return value
    grouped = isinstance(value, List) and site in (PARAM, RESULT)
    t = value.element if grouped else value
    if isinstance(t, EpicTensorType):
        if t.location not in site.allowed_locations:
            raise annotation_error(label, node, site.location_rule or site.accepted_forms)
        if t.mutable and t.location is not slm:
            raise annotation_error(label, node, "only .at(slm) parameters may be mutable")
        if t.is_optional and (not site.allows_optional or grouped):
            raise annotation_error(label, node, site.accepted_forms)
        if site is EXTERN_PARAM and t.location is None:
            return t.at(slm)
    elif not isinstance(t, EpicDataType):
        raise annotation_error(label, node, site.accepted_forms)
    elif t is f16 and site in (EXTERN_PARAM, EXTERN_RESULT):
        raise annotation_error(label, node, "external C functions cannot pass scalar f16 by value")
    return value


def check_dimension_names(dims, params, scope):
    seen = {}
    for name in sorted(dims):
        if name in params:
            raise CompileError(f"'{name}' is both a parameter and an epic.dynamic_dim() dimension size")
        symbol = scope[name]
        if symbol in seen:
            raise CompileError(f"'{name}' is an alias of '{seen[symbol]}'")
        seen[symbol] = name


def read_parameters(tree, site, scope):
    for arg in positional_parameters(tree):
        with locate_errors(arg):
            label = f"Parameter '{arg.arg}'"
            if site is EXTERN_PARAM:
                label += f" of @epic.extern '{tree.name}'"
            if arg.annotation is None:
                raise CompileError(f"{label} requires a type annotation")
            typ = read_annotation(arg.annotation, site, label, scope)
        yield arg, typ


def read_results(tree, site, scope, params, constants):
    node = tree.returns
    if node is None or is_none_literal(node) or isinstance(node, ast.Name) and node.id == "NoneType":
        return []
    multiple = isinstance(node, ast.Tuple)
    results = []
    for i, part in enumerate(node.elts if multiple else (node,)):
        label = (f"Result {i} of @epic.extern '{tree.name}'" if site is EXTERN_RESULT
                 else f"The result of '{tree.name}'")
        with locate_errors(part):
            t = read_annotation(part, site, label, scope, params=params, constants=constants)
            if multiple and isinstance(t, List):
                raise annotation_error(label, node, "a List must be the only result")
            if multiple and isinstance(t, EpicTensorType) and t.is_optional:
                raise annotation_error(label, node, "is a tuple holding an Optional, which lowers to two results")
            results.append(t)
    return results
