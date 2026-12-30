# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

from epic._mlir import ir
from epic._mlir.dialects import epic

from ..type_system import EpicDataType, EpicType, Location, index_


def mlir_scalar_type(dtype: EpicDataType) -> ir.Type:
    if dtype is index_:
        return ir.IndexType.get()
    if not dtype.is_float:
        return ir.IntegerType.get_signless(dtype.bitwidth)
    return {16: ir.F16Type, 32: ir.F32Type, 64: ir.F64Type}[dtype.bitwidth].get()


def mlir_type(typ: EpicType) -> ir.Type:
    if isinstance(typ, EpicDataType):
        return mlir_scalar_type(typ)
    encoding = None
    if typ.location not in (None, Location.SLM):
        encoding = ir.Attribute.parse(f"#epic.loc<{typ.location.value}>")
    return tensor_type(typ.shape, mlir_scalar_type(typ.dtype), encoding)


def type_attrs(typ) -> dict:
    attrs = {}
    if typ.dtype.is_unsigned:
        attrs[epic.UNSIGNED_ATTRIBUTE] = ir.UnitAttr.get()
    if any(not isinstance(d, int) for d in typ.shape):
        i64 = ir.IntegerType.get_signless(64)
        entries = [ir.IntegerAttr.get(i64, d) if isinstance(d, int) else ir.StringAttr.get(d.name)
                   for d in typ.shape]
        attrs[epic.DIM_EXPR_ATTRIBUTE] = ir.ArrayAttr.get(entries)
    return attrs


def tensor_type(shape, elem, encoding=None):
    dims = [d if isinstance(d, int) else ir.ShapedType.get_dynamic_size() for d in shape]
    return ir.RankedTensorType.get(dims, elem, encoding=encoding)


def value_type(value):
    elem = mlir_scalar_type(value.dtype)
    return tensor_type(value.shape, elem) if value.is_tensor else elem
