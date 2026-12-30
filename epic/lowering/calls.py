# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

import math

from epic._mlir import ir
from epic._mlir.dialects import epic, tensor

from ..frontend.extern import ExternDecl
from ..type_system import EpicDataType
from . import mlir_types


def call_extern(op, args, decl, shape):
    outputs = [tensor.empty(shape(op.results[i]), mlir_types.mlir_scalar_type(t.dtype))
               for i, t in decl.array_results.items()]
    operands = outputs + args
    types = [operands[i].type for i in decl.written_operand_indices]
    if decl.scalar_result:
        types.insert(0, mlir_types.mlir_scalar_type(decl.scalar_result))
    factor = math.prod(op.args[i].literal for i in decl.cost_constants) if decl.cost_constants else None
    call = epic.CallExternalOp(types, decl.name, operands, ops_per_call_factor=factor)
    results = list(call.results)
    if decl.scalar_index:
        results.insert(decl.scalar_index, results.pop(0))
    return tuple(results)


def emit_declaration(decl: ExternDecl) -> None:
    inputs, attrs = [], []
    for operand in decl.operands.values():
        elem = mlir_types.mlir_scalar_type(operand.dtype)
        if isinstance(operand, EpicDataType):
            inputs.append(elem)
            attrs.append(mlir_types.type_attrs(operand))
        else:
            inputs.append(ir.RankedTensorType.get([ir.ShapedType.get_dynamic_size()] * len(operand.shape), elem))
            attrs.append({})
    results = [mlir_types.mlir_scalar_type(decl.scalar_result)] if decl.scalar_result else []
    result_attrs = mlir_types.type_attrs(decl.scalar_result) if results else {}
    lengths = [index for pair in decl.dynamic_dim_sites.values() for index in pair]
    epic.ExternOp(
        decl.name, ir.TypeAttr.get(ir.FunctionType.get(inputs, results)), devices=decl.devices,
        arg_attrs=attrs if any(attrs) else None, res_attrs=[result_attrs] if result_attrs else None,
        ops_per_call=decl.ops_per_call, ops_per_call_dims=decl.cost_dimensions,
        mut=decl.written_operand_indices, write_only=decl.output_indices, lengths=lengths)
