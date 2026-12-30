# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

import ast

from ..errors import CompileError
from ..type_system import EpicDataType, EpicTensorType, is_sign_conflict
from . import operators, subscripts
from .annotations import annotation_error, is_none_literal
from .extern import ExternCall
from .ir import Value
from .shapes import render_shape
from .type_rules import check_tensor, list_literal_dtype, mismatch


def declared(builder, value, typ, label):
    if isinstance(typ, EpicDataType):
        if value.is_tensor:
            raise CompileError(f"{label}: the value is {value.type}, and the scalar {typ} is required")
        return builder.convert(value, typ, label, exact=True)
    target = builder.typed(typ)
    if value.is_tensor:
        check_tensor(value, target, label)
        return builder.cast(value, typ.dtype)
    return builder.emit('fill', [builder.convert(value, typ.dtype, label)], target)


def returned(builder, value, required):
    label = f"The return of '{builder.tree.name}'"
    if not required.is_tensor and not value.is_tensor:
        return builder.convert(value, required.dtype, label, exact=True)
    if not value.same_storage_type(required):
        raise CompileError(f"{label} returns {value.type}, and its result is declared {required.type}")
    if is_sign_conflict(value.dtype.signedness, required.dtype.signedness):
        raise mismatch(label, f"element type {required.dtype}", f"element type {value.dtype}")
    return value if value.dtype.numpy == required.dtype.numpy else builder.cast(value, required.dtype)


def packed_return(builder, call):
    tree, types = builder.tree, builder.signature.declared_results

    def error(reason):
        return annotation_error(f"The result of '{tree.name}'", tree.returns, reason)

    if not types:
        raise error("is `epic.compact(x, mask)` and declares no type")
    if isinstance(tree.returns, ast.Tuple):
        raise error("is a tuple and `epic.compact(x, mask)`")
    typ = types[0]
    if not isinstance(typ, EpicTensorType):
        raise error("is a scalar and epic.compact packs along a dimension")
    if typ.is_optional:
        raise error("is Optional and packed")
    data, indices, count = operators.compact(builder, call, returning=True)
    required = builder.typed(typ)
    if data.shape != required.shape:
        raise error(f"is declared {list(typ.shape)} and epic.compact packs a value "
                    f"of dimension size {list(data.shape)}")
    return returned(builder, data, required), indices, count


def optional(builder, value, name=None):
    typ = builder.signature.optional_result
    if typ is None:
        raise CompileError(f"'{name}' is assigned None, and the program returns no Optional")
    if name in builder.bindings.declared:
        raise CompileError(f"'{name}' is assigned None and has a declared type. Remove the declaration")
    if value is None:
        prior = builder.env.get(name)
        payload = prior[0] if isinstance(prior, tuple) else builder.emit('empty', (), builder.typed(typ))
    else:
        payload = declared(builder, value, typ, "The value of an Optional result")
    return payload, builder.literal(value is not None)


def make_list(builder, elems, target):
    typ = builder.bindings.declared.get(subscripts.whole_name(target)) if target else None
    if not isinstance(typ, EpicTensorType):
        if not elems:
            raise CompileError("Empty list literal is not allowed")
        constants = []
        for elt in elems:
            value = builder.bindings.number(elt)
            if value is None:
                raise CompileError(f"List literal elements must be compile-time constants, got: {ast.dump(elt)}")
            constants.append(value)
        typ = list_literal_dtype(constants).storage[len(elems)]
    if len(typ.shape) != 1:
        raise CompileError(f"List literal initialization only supports 1D tensors. Got shape: {render_shape(typ.shape)}")
    if typ.shape[0] != len(elems):
        raise CompileError(f"List literal size mismatch: expected {typ.shape[0]} elements, got {len(elems)}")
    args = []
    for i, elt in enumerate(elems):
        value = builder.expr(elt)
        label = f"Element {i} of the list"
        if value.is_tensor:
            raise mismatch(label, "a scalar", value.type)
        args.append(builder.convert(value, typ.dtype, label))
    return builder.emit('list', args, Value(typ.dtype, typ.shape))


def needs_snapshot(builder, stmt, name, value):
    mutated = stmt.mutated_after
    if name in mutated:
        return value.base is not None or value in builder.env.values()
    return any(value.shares_buffer(builder.env.get(source)) for source in mutated)


def assign(builder, stmt):
    node = stmt.node
    targets, declarations = stmt.targets, builder.bindings.declared
    expr = node.value
    if expr is None:
        name = node.target.id
        typ = declarations[name]
        builder.env[name] = builder.emit('empty', (), builder.typed(typ))
        return
    selection = None
    augmented = isinstance(node, ast.AugAssign)
    if augmented:
        target, = targets
        if isinstance(target, ast.Subscript):
            selection = subscripts.select(builder, target)
        old = selection.read(builder) if selection else builder.expr(target)
        values = [operators.binary(builder, type(node.op), old, builder.expr(expr),
                                   f"'{ast.unparse(node)}'", (node.target, expr))]
    elif isinstance(call := builder.bindings.resolved(expr), ExternCall):
        values = call.emit(builder)
    elif stmt.unpack:
        values = operators.compact(builder, call)
    else:
        target, = targets
        if isinstance(target, ast.Name) and is_none_literal(expr):
            builder.env[target.id] = optional(builder, None, target.id)
            return
        values = [builder.expr(expr, target)]
    for target, value in zip(targets, values, strict=True):
        if isinstance(target, ast.Subscript):
            region = selection or subscripts.select(builder, target)
            builder.env[target.value.id] = region.write(builder, target, value)
            continue
        name = target.id
        if value.is_tensor and needs_snapshot(builder, stmt, name, value):
            value = builder.emit('snapshot', [value], Value(value.dtype, value.shape))
        if name in stmt.carried and name in builder.bindings.none_assigned:
            builder.env[name] = optional(builder, value, name)
            continue
        label = f"The value assigned to '{name}'"
        if name in declarations:
            value = declared(builder, value, declarations[name], label)
        elif augmented or (name in stmt.carried and name in builder.env):
            current = builder.env[name]
            if current.is_tensor != value.is_tensor:
                raise CompileError(f"{label}: the value is {value.type}, and '{name}' is "
                                   f"{current.type}. Assign another name")
            if value.is_tensor:
                check_tensor(value, current, label)
            elif augmented and current.dtype is not value.dtype.storage:
                value = builder.convert(value, current.dtype, label, exact=True)
        builder.env[name] = value
