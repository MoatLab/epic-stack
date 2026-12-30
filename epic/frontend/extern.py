# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import ast
import dataclasses
import sys
from collections import ChainMap, OrderedDict
from copy import copy
from functools import partial
from pathlib import Path
from typing import Callable

from ..errors import CompileError, locate_errors
from ..type_system import EpicDataType, EpicTensorType, EpicType, const, i64
from .annotations import EXTERN_PARAM, EXTERN_RESULT, check_dimension_names, read_parameters, read_results
from .expansion import source_tree
from .ir import Value
from .type_rules import check_tensor, mismatch


@dataclasses.dataclass
class ExternDecl:
    name: str
    params: OrderedDict
    results: list[EpicType]
    devices: list | None
    cost: dataclasses.InitVar[int | str | None]
    origin: str = dataclasses.field(compare=False)
    body: Callable | None = dataclasses.field(compare=False, repr=False)

    ops_per_call: int | None = dataclasses.field(init=False)
    cost_constants: list[int] = dataclasses.field(init=False, default_factory=list)
    cost_dimensions: list[int] = dataclasses.field(init=False, default_factory=list)

    def __post_init__(self, cost):
        self.array_results = {i: t for i, t in enumerate(self.results) if isinstance(t, EpicTensorType)}
        scalars = [(i, t) for i, t in enumerate(self.results) if isinstance(t, EpicDataType)]
        if len(scalars) > 1:
            raise _extern_error(self.name, "it declares more than one scalar result")
        self.scalar_index, self.scalar_result = scalars[0] if scalars else (None, None)
        outputs = {f"result{i}": t for i, t in enumerate(self.array_results.values())}
        for pos, name in enumerate(outputs):
            if name in self.params:
                raise _extern_error(self.name, f"parameter '{name}' has the name the C function "
                                    f"gives its array result {pos}")

        offset = len(outputs)
        self.operands = outputs | {name: i64 if t is const else t for name, t in self.params.items()}
        # The ABI uses the first occurrence, including outputs. Costs refer only to inputs.
        self.mutable_param_indices = []
        self.dynamic_dim_sites, input_dims = {}, {}
        for pos, typ in enumerate(self.operands.values()):
            if not isinstance(typ, EpicTensorType):
                continue
            if pos >= offset and typ.mutable:
                self.mutable_param_indices.append(pos - offset)
            for axis, symbol in typ.symbolic_axes.items():
                self.dynamic_dim_sites.setdefault(symbol, (pos, axis))
                if pos >= offset:
                    input_dims.setdefault(symbol, (pos, axis))
        self.output_indices = list(range(offset))
        self.written_operand_indices = [*self.output_indices, *(offset + i for i in self.mutable_param_indices)]
        self.ops_per_call = self.resolve_cost(cost, input_dims)

    def resolve_cost(self, cost, dims):
        if cost is None or type(cost) is int:
            return cost
        if not isinstance(cost, str):
            raise _extern_error(self.name, f"ops_per_call must be an operation count or an expression over "
                                f"the parameters, got {cost!r}")
        constants = {name: i for i, (name, t) in enumerate(self.params.items()) if t is const}
        try:
            expr = ast.parse(cost, mode="eval").body
        except SyntaxError as exc:
            raise _extern_error(self.name, f"ops_per_call {cost!r}: {exc.msg}") from None
        factor = 1
        terms = [expr]
        while terms:
            node = terms.pop()
            match node:
                case ast.BinOp(left, ast.Mult(), right):
                    terms.extend((right, left))
                case ast.Constant(value) if type(value) is int:
                    factor *= value
                case ast.Name(name) if name in constants:
                    self.cost_constants.append(constants[name])
                case ast.Name(name) if name in dims:
                    self.cost_dimensions.extend(dims[name])
                case ast.Name(name):
                    raise _extern_error(self.name, f"ops_per_call {cost!r} names '{name}', which is "
                                        "neither a const parameter nor a dimension size of a tensor parameter")
                case _:
                    raise _extern_error(self.name, f"ops_per_call {cost!r} has the term '{ast.unparse(node)}'; "
                                        "ops_per_call is a product of integer literals, const parameters "
                                        "and the dimension sizes of tensor parameters")
        return factor

    def check_name(self, program):
        from epic._mlir.dialects.epic import C_INTERFACE_PREFIX

        prefixes = ("epic_", C_INTERFACE_PREFIX, f"{program}_")
        prefix = program if self.name == program else next((p for p in prefixes if self.name.startswith(p)), None)
        if prefix is not None:
            raise CompileError(
                f"the program '{program}' calls the extern '{self.name}', whose name begins '{prefix}'; "
                f"names beginning 'epic_', '{C_INTERFACE_PREFIX}' or '{program}_', and '{program}' itself, "
                "are symbols of the runtime and of the compiled program")

    def c_prototype(self) -> str:
        result = self.scalar_result.c_name if self.scalar_result else "void"
        args = []
        for pos, (name, typ) in enumerate(self.operands.items()):
            dtype = typ.dtype.c_name
            if isinstance(typ, EpicDataType):
                args.append(f"{dtype} {name}")
            else:
                qualifier = "" if pos in self.written_operand_indices else "const "
                args.append(f"{qualifier}{dtype} *{name}")
        args.extend(f"int64_t {symbol}" for symbol in self.dynamic_dim_sites)
        return f"{result} {self.name}({', '.join(args) or 'void'});"

    def bind(self, call, targets):
        args, params = call.args, list(self.params)
        if call.keywords:
            keys = ', '.join(str(kw.arg) for kw in call.keywords)
            raise CompileError(f"'{self.name}' takes no keyword argument; got {keys}")
        if len(args) != len(params):
            names = ', '.join(params) or 'none'
            raise CompileError(f"call to '{self.name}' passes {len(args)} argument(s), "
                               f"but the declaration has {len(params)} parameter(s) ({names})")
        mutable = self.mutable_param_indices
        count = len(self.results)
        if targets is None and mutable:
            names = ', '.join(params[p] for p in mutable)
            raise CompileError(f"'{self.name}' writes its .mut() parameter(s) {names} "
                               f"and is called inside an expression")
        if targets is None and count > 1:
            raise CompileError(f"'{self.name}' has {count} results and is called inside an expression")
        if targets and len(targets) != count:
            raise CompileError(f"'{self.name}' has {count} declared result(s) and the "
                               f"assignment names {len(targets)}; a written argument is not assigned")
        for pos in mutable:
            arg, param = args[pos], params[pos]
            if not isinstance(arg, ast.Name):
                raise CompileError(
                    f"Argument '{ast.unparse(arg)}' of '{self.name}' is at the .mut() "
                    f"parameter '{param}', which the callee writes")
        writes = tuple(args[i].id for i in mutable)
        destinations = targets or (None,) * count
        return ExternCall(self, tuple(args), writes, destinations)


@dataclasses.dataclass(frozen=True, slots=True)
class ExternCall:
    decl: ExternDecl
    args: tuple
    written_names: tuple[str, ...]
    result_names: tuple[str | None, ...]

    def check_aliases(self, values):
        for i in self.decl.mutable_param_indices:
            for j, other in enumerate(values):
                if i != j and other.shares_buffer(values[i]):
                    raise CompileError(
                        f"'{self.decl.name}' writes '{self.args[i].id}' and takes "
                        f"'{ast.unparse(self.args[j])}' beside it, so the callee gets two overlapping buffers")

    def emit(self, builder):
        decl = self.decl
        args, dims = list(map(builder.expr, self.args)), {}
        self.check_aliases(args)
        for i, (name, param) in enumerate(decl.params.items()):
            value = args[i]
            label = (f"Argument {i} to C function '{decl.name}'\n"
                     f"  Position: parameter {i} ({name})")
            if isinstance(param, EpicTensorType):
                if not value.is_tensor:
                    raise mismatch(label, f"a tensor of rank {len(param.shape)}, declared {param}",
                                   f"the scalar {value.type}")
                if len(param.shape) != len(value.shape):
                    raise mismatch(label, f"rank {len(param.shape)}", f"rank {len(value.shape)}, in {value.type}")
                check_tensor(value, Value(param.dtype, param.shape_for(dims, value.shape)), label)
                value = builder.cast(value, param.dtype)
            elif value.is_tensor:
                raise mismatch(label, f"a scalar, declared {param}", f"the tensor {value.type}")
            elif param is const:
                if type(value.python_value) is not int:
                    raise mismatch(label, "an integer fixed at compile time, declared const", f"'{ast.unparse(self.args[i])}'")
                dims[name] = value.python_value
                value = builder.literal(value.python_value, i64)
            else:
                value = builder.convert(value, param, f"Argument {i} of '{decl.name}', parameter "
                                        f"'{name}' declared {param}", exact=True)
            args[i] = value
        results = self.results(builder, dims)
        writes = [copy(args[i]) for i in decl.mutable_param_indices]
        builder.emit('external', args, tuple(results + writes), decl=decl)
        builder.env.update(zip(self.written_names, writes, strict=True))
        return results

    def results(self, builder, dims):
        results = [Value(t.dtype) for t in self.decl.results]
        for index, (i, result) in enumerate(self.decl.array_results.items()):
            missing = [name for name in result.symbolic_axes.values() if name not in dims]
            if missing:
                target = destination(builder, self.decl, index, result, self.result_names[i], missing)
                results[i].shape = result.shape_for(dims, target.shape)
                check_tensor(target, results[i], f"Array result {index} of '{self.decl.name}'")
            else:
                results[i].shape = result.shape_for(dims)
        return results


def destination(builder, decl, index, result, name, missing):
    dims = ', '.join(missing)
    label = (f"Array result {index} of '{decl.name}' has the dimension size "
             f"{dims}, which no parameter of the declaration states")
    value = builder.env.get(name)
    typ = builder.bindings.declared.get(name)
    if isinstance(typ, EpicTensorType) and value is None:
        value = builder.typed(typ)
    if not isinstance(value, Value) or not value.is_tensor:
        raise CompileError(
            f"{label}, so the call site states it: assign the result "
            f"to an annotated name, `r: {result.dtype.name}[...] = epic.extern.{decl.name}(...)`, or to a buffer declared "
            f"before the call")
    if value.dtype.storage != result.dtype.storage or len(value.shape) != len(result.shape):
        raise CompileError(f"{label}; it is assigned to '{name}', which holds {value.type} "
                           f"where the result is {result.dtype.name} of rank {len(result.shape)}")
    return value


HEADER_NAME = "epic_externs.h"


def write_header(decls: list[ExternDecl], directory: Path) -> None:
    path = directory / HEADER_NAME
    prototypes = [decl.c_prototype() for decl in sorted(decls, key=lambda decl: decl.name)]
    path.write_text("\n".join([
        "#ifndef EPIC_EXTERNS_H", "#define EPIC_EXTERNS_H", "",
        "#include <stdbool.h>", "#include <stdint.h>", "",
        "typedef uint16_t float16_t;", "", *prototypes, "", "#endif", "",
    ]))


def _extern_error(func_name: str, msg: str) -> CompileError:
    return CompileError(f"@epic.extern '{func_name}': {msg}")


def _read_devices(func_name: str, devices: object) -> list | None:
    if devices is None:
        return None
    if (not isinstance(devices, (list, tuple))
            or not all(isinstance(device, str) for device in devices)):
        raise _extern_error(func_name, f"devices must be device names, got {devices!r}")
    if not devices:
        raise _extern_error(func_name, "devices is empty: no build target is named")
    return list(dict.fromkeys(devices))


def extern(func=None, *, devices=None, ops_per_call=None):
    """Declare a C function by its annotated Python signature."""
    if func is None:
        return partial(extern, devices=devices, ops_per_call=ops_per_call)
    func_def = source_tree(func)
    scope = ChainMap(sys._getframe(1).f_locals, func.__globals__)
    func_name = func.__name__
    with locate_errors(func_def):
        devices = _read_devices(func_name, devices)
        params = OrderedDict((arg.arg, typ) for arg, typ in read_parameters(func_def, EXTERN_PARAM, scope))
        constants = {name: t for name, t in params.items() if t is const}
        results = read_results(func_def, EXTERN_RESULT, scope, params, constants)
        origin = f"{func.__module__}.{func.__qualname__}"
        has_body = any(not (isinstance(stmt, ast.Pass) or isinstance(stmt, ast.Expr)
                            and isinstance(stmt.value, ast.Constant)) for stmt in func_def.body)
        decl = ExternDecl(func_name, params, results, devices, ops_per_call, origin, func if has_body else None)
        check_dimension_names(decl.dynamic_dim_sites, params, scope)
        func._epic_extern_decl = decl
    return func
