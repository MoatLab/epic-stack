# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

from ._epic_ops_gen import *
from ._epic_enum_gen import *
from .._mlir_libs._mlirRegisterEverything.epic import *
from . import arith as _arith
from ..ir import ArrayAttr, AttrBuilder, register_attribute_builder

for _named, _upstream in (("Epic_DeviceNamesAttr", "StrArrayAttr"),
                          ("Epic_MemRefTypeAttr", "MemRefTypeAttr"),
                          ("Epic_FunctionTypeAttr", "TypeAttr")):
    register_attribute_builder(_named)(AttrBuilder.get(_upstream))


@register_attribute_builder("Epic_CombineKindsAttr")
def _combine_kinds(kinds, context):
    kind = AttrBuilder.get("AtomicRMWKindAttr")
    return ArrayAttr.get(
        [kind(_arith.AtomicRMWKind[k] if isinstance(k, str) else k,
              context=context) for k in kinds],
        context=context)
