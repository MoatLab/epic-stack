# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

import ctypes
import traceback

import numpy as np

from epic._mlir.runtime import np_to_memref


class Graph:

    def __init__(self, path):
        import onnx.helper
        import onnx.reference
        self.path = path
        model = onnx.load(path)
        self.dims = [v.name for v in model.graph.input if v.type.denotation == "ai.epic.dim"]
        self.names = [v.name for v in (*model.graph.input, *model.graph.output)]
        self.buffers = {}
        for value in [*model.graph.input, *model.graph.output]:
            if value.name in self.dims:
                continue
            tensor = value.type.tensor_type
            shape = tuple(d.dim_param or d.dim_value for d in tensor.shape.dim)
            dtype = onnx.helper.tensor_dtype_to_np_dtype(tensor.elem_type)
            desc = np_to_memref.make_nd_memref_descriptor(len(shape), np_to_memref.as_ctype(dtype))
            self.buffers[value.name] = shape, ctypes.POINTER(desc)
        self.reference = onnx.reference.ReferenceEvaluator(model)

    def launch(self, operands):
        addrs = dict(zip(self.names, operands, strict=True))
        inputs = {name: np.array([ctypes.c_int64.from_address(addrs[name]).value], dtype=np.int64)
                  for name in self.dims}
        outputs = {}
        for name, (shape, descriptor) in self.buffers.items():
            expected = tuple(int(inputs[d][0]) if isinstance(d, str) else d for d in shape)
            array = np_to_memref.ranked_memref_to_numpy(ctypes.cast(addrs[name], descriptor))
            if array.shape != expected or not array.flags.c_contiguous:
                raise ValueError(f"{name} expects a dense buffer of shape {expected}, got "
                                 f"{array.shape} with byte strides {array.strides}")
            if name in self.reference.input_names:
                inputs[name] = array
            else:
                outputs[name] = array
        for name, value in zip(self.reference.output_names, self.reference.run(None, inputs), strict=True):
            target = outputs[name]
            if (value.dtype, value.shape) != (target.dtype, target.shape):
                raise ValueError(f"{name} is {value.dtype}{list(value.shape)} and its buffer "
                                 f"{target.dtype}{list(target.shape)}")
            np.copyto(target, value)


def evaluator(graphs):
    if not graphs:
        return None

    @ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.c_int)
    def launch(kernel_index, operands, count):
        try:
            graphs[kernel_index].launch(operands[:count])
            return True
        except Exception:
            traceback.print_exc()
            return False

    return launch
