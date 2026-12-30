# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

from epic._mlir import ir
from epic._mlir.dialects import epic, func, tensor

from ..type_system import index_
from . import mlir_types
from .body_builder import Lowering
from .calls import emit_declaration


def mlir_text(program) -> str:
    return lower(program).operation.get_asm(assume_verified=True)


def lower(program) -> ir.Module:
    dialects = ("affine", "arith", "cf", "epic", "func", "linalg", "math", "scf", "tensor")
    with ir.Context(load_on_create_dialects=dialects), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            for decl in program.extern_decls:
                emit_declaration(decl)
            op = declare_function(program)
            with ir.InsertionPoint(op.entry_block):
                results = Lowering(op.entry_block).run(program.body, op.arguments)
                func.ReturnOp([drop_location(v) for v in results])
        module.operation.verify()
        return module


def declare_function(program):
    signature = program.signature
    inputs, arg_attrs = [], []
    for param, typ in signature.param_types.items():
        inputs.append(mlir_types.mlir_type(typ))
        entry = mlir_types.type_attrs(typ)
        entry[epic.PARAM_ATTRIBUTE] = ir.StringAttr.get(param)
        if param in signature.mut_params:
            entry[epic.MUTABLE_ATTRIBUTE] = ir.BoolAttr.get(True)
        if typ is index_ or param in signature.index_args:
            entry[epic.READ_AS_INDEX_ATTRIBUTE] = ir.UnitAttr.get()
        arg_attrs.append(entry)

    outputs = [mlir_types.value_type(v) for v in program.body.results]
    result_attrs = []
    shape_sources = program.results if signature.packed else signature.declared_results
    for pos, value in enumerate(program.results):
        entry = mlir_types.type_attrs(shape_sources[pos] if pos < len(shape_sources) else value.dtype)
        if pos in signature.handles:
            entry[epic.RESULT_IS_HANDLE_ATTRIBUTE] = ir.UnitAttr.get()
        result_attrs.append(entry)
    for index in signature.updates.values():
        arg = ir.IntegerAttr.get(ir.IntegerType.get_signless(64), index)
        result_attrs.append({epic.MUT_ARG_ATTRIBUTE: arg})

    op = func.FuncOp(program.name, (inputs, outputs), visibility="public")
    if arg_attrs:
        op.arg_attrs = attribute_array(arg_attrs)
    if any(result_attrs):
        op.result_attrs = attribute_array(result_attrs)
    op.add_entry_block()
    return op


def attribute_array(entries):
    return ir.ArrayAttr.get([ir.DictAttr.get(entry) for entry in entries])


def drop_location(value):
    if not isinstance(value.type, ir.RankedTensorType) or value.type.encoding is None:
        return value
    return tensor.cast(ir.RankedTensorType.get(value.type.shape, value.type.element_type), value)
