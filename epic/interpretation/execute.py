# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

import ctypes
import linecache
import math
import os
import tempfile
from pathlib import Path

import numpy as np

import epic
from ..driver import toolchain
from ..errors import SimulationError
from ..frontend.extern import write_header
from ..frontend.ir import Interpreter
from ..type_system import EpicTensorType, const, flash
from .values import ELEMENTWISE, OPERATIONS, Value, elementwise, index_value, pooling, tiles


_PROGRAM_ERRORS = (SimulationError, IndexError, ValueError, ArithmeticError, TypeError,
                   AttributeError)


def call(program, args, named):
    signature = program.signature
    given = signature.bind(args, named, error=SimulationError)
    for name in signature.mut_params:
        value = given[name]
        if not isinstance(value, np.ndarray) or not value.flags.writeable:
            raise TypeError(f"'{name}' requires a writable NumPy array for .mut()")
    results, _ = _execute(program, given)
    return signature.results(result.data for result in results)


def run(program, given, *, unwritten_fill=0):
    mutable = program.signature.mut_params
    if mutable:
        given = given | {name: np.asanyarray(given[name]).copy() for name in mutable}
    results, inputs = _execute(program, given, unwritten_fill)
    return [_masked(result) for result in results], {name: _masked(inputs[i]) for name, i in mutable.items()}


def _inputs(signature, given):
    inputs = []
    for name, typ in signature.param_types.items():
        array = given[name]
        if isinstance(typ, EpicTensorType) and not isinstance(array, np.ndarray):
            if typ.location is flash and isinstance(array, (str, os.PathLike)):
                array = Path(array).read_bytes()
            if not isinstance(array, (bytes, bytearray, memoryview)):
                raise SimulationError(f"'{name}' requires array data for simulation")
            shape = typ.shape_for(given)
            array = np.frombuffer(array, typ.dtype.numpy, count=math.prod(shape)).reshape(shape)
        data = np.asarray(array, dtype=typ.dtype.numpy).view()
        if name in signature.index_args and data < 0:
            raise SimulationError(f"index {data} given for '{name}' must be nonnegative")
        if name not in signature.mut_params:
            data.flags.writeable = False
        inputs.append(Value(data, np.ma.getmask(array)))
    return inputs


def _execute(program, given, unwritten_fill=0):
    signature = program.signature
    inputs = _inputs(signature, given)
    frame = _Frame(program, unwritten_fill)
    try:
        with np.errstate(all="ignore"):
            outputs = frame.run(program.body, inputs)
            frame.line = program.body.return_line
            for typ, value in zip(signature.declared_results, outputs):
                if isinstance(typ, EpicTensorType) and typ.symbolic_axes:
                    shape = typ.shape_for(given)
                    if value.data.shape != shape:
                        raise SimulationError(f"a result of shape {list(value.data.shape)} does not fit "
                                              f"the shape {list(shape)}")
            results, returned_buffers = [], set()
            for value in outputs[:len(program.results)]:
                # Inputs enter the frame as views. A fresh buffer can leave it once.
                flags = value.data.flags
                if not flags.owndata or not flags.carray or id(value.data) in returned_buffers:
                    value = value.copy()
                returned_buffers.add(id(value.data))
                results.append(value)
            return results, inputs
    except _PROGRAM_ERRORS as error:
        line = frame.line
        text = linecache.getline(program.filename, line).strip() if line else ""
        cause = "" if isinstance(error, SimulationError) else type(error).__name__ + ": "
        raise SimulationError(f"{program.filename}:{line}: {cause}{error}\n    {text}", line) from (
            None if isinstance(error, SimulationError) else error)


def bind_externs(program):
    if not program.sources:
        return {}
    with tempfile.TemporaryDirectory(prefix="epic-simulate-") as directory:
        write_header(program.extern_decls, Path(directory))
        library = toolchain.compile_shared(
            program.cc, program.sources, Path(directory, "externs.so"),
            [f"-I{directory}", f"-I{epic.RUNTIME_INCLUDE}", "-lm"], error=_rejected_sources)
        lib = ctypes.CDLL(str(library))
    functions = {}
    for decl in program.extern_decls:
        fn = getattr(lib, decl.name, None)
        if fn is None:
            continue
        scalar = decl.scalar_result
        fn.restype = np.ctypeslib.as_ctypes_type(scalar.numpy) if scalar else None
        args = [ctypes.c_void_p if isinstance(t, EpicTensorType) else np.ctypeslib.as_ctypes_type(t.dtype.numpy)
                for t in decl.operands.values()]
        fn.argtypes = args + [ctypes.c_int64] * len(decl.dynamic_dim_sites)
        functions[decl.name] = fn
    return functions


def _rejected_sources(summary, output, command):
    return SimulationError(f"the C compiler rejects `sources`:\n{output}")


class _Frame(Interpreter):
    def __init__(self, program, unwritten_fill):
        super().__init__()
        self.program = program
        self.unwritten_fill = unwritten_fill

    def size(self, dim):
        return int(super().size(dim))

    def constant(self, value):
        return Value(np.array(value.literal, value.dtype.numpy))

    def empty(self, result):
        return Value(np.full(self.shape(result), self.unwritten_fill, result.dtype.numpy), True)

    def execute(self, op, args):
        name, attrs = op.name, op.attrs
        if name in ELEMENTWISE:
            return elementwise(ELEMENTWISE[name], *args)
        if name in OPERATIONS:
            return OPERATIONS[name](*args, **attrs)
        match name:
            case 'if':
                branch = attrs['then'] if args[0] else attrs['otherwise']
                return self.run(branch)
            case 'range' | 'tiles':
                body = attrs['body']
                if name == 'range':
                    indices, state = map(index_value, range(*map(int, args[:3]))), args[3:]
                else:
                    indices, state = tiles(args[0], attrs['rows']), args[1:]
                for induction in indices:
                    state = self.run(body, (induction, *state))
                return state
            case 'external':
                return self.call_extern(op, args, attrs['decl'])
            case 'require':
                if not args[0]:
                    raise SimulationError("the required condition does not hold")
            case 'lock_end':
                return
            case 'empty':
                return self.empty(op.result)
            case 'fill':
                shape = self.shape(op.result)
                return args[0].map(lambda a: np.full(shape, a, a.dtype))
            case 'list':
                return Value(np.array([v.data for v in args], op.result.dtype.numpy), [v.unwritten for v in args])
            case 'snapshot':
                return args[0].copy()
            case 'lock_begin':
                return args[0]
            case 'cast':
                return args[0].cast(op.result.dtype.numpy)
            case 'read':
                return args[0][self.index(args[0], attrs['parts'])]
            case 'write' | 'overwrite':
                index = self.index(args[0], attrs['parts']) if name == 'write' else ...
                args[0][index] = args[1]
                return args[0]
            case 'gather':
                rows = args[0].gather(args[1])
                if len(rows.data) == self.size(op.result.shape[0]):
                    return rows
                gathered = self.empty(op.result)
                gathered[:len(rows.data)] = rows
                return gathered
            case 'tile_length':
                return index_value(len(args[0].data))
            case 'prefix_size':
                return index_value(min(max(0, int(args[0])), int(args[1])))
            case 'clamp':
                limit = self.size(attrs['total']) - self.size(attrs['size'])
                return index_value(max(0, min(int(args[0]), limit)))
            case 'pooling':
                return pooling(args[0], op.result.shape, attrs['window'])
            case 'reshape':
                shape = self.shape(op.result)
                return args[0].map(lambda a: a.reshape(shape))
            case _:
                raise NotImplementedError(name)

    def index(self, array, parts):
        indices = []
        for dim, (part, size) in enumerate(zip(self.parts(parts), array.data.shape, strict=True)):
            if isinstance(part, tuple):
                start, count = part
                end = start + count
                if not 0 <= start <= end <= size:
                    raise SimulationError(f"window [{start}, {end}) is outside dimension {dim} of size {size}")
                indices.append(slice(start, end))
            else:
                index = part.number("index")
                if not 0 <= index < size:
                    raise SimulationError(f"index {index} is outside dimension {dim} of size {size}")
                indices.append(index)
        return tuple(indices)

    def call_extern(self, op, args, decl):
        converted = [_extern_arg(name, typ, arg) for (name, typ), arg in zip(decl.params.items(), args)]
        results = [np.zeros(self.shape(r), r.dtype.numpy) for r in op.results[:len(decl.results)]]
        if decl.body is not None:
            body_values = decl.body(*converted)
            body_values = body_values if isinstance(body_values, tuple) else (body_values,)
            for i, result in enumerate(results):
                result[...] = body_values[i]
        else:
            self.call_c(decl, results, converted)
        return tuple([Value(result) for result in results] + [args[i] for i in decl.mutable_param_indices])

    def call_c(self, decl, results, given):
        function = self.program.cached(bind_externs).get(decl.name)
        if function is None:
            raise SimulationError(f"{decl.name} has no Python body, and no C file in `sources` "
                                  f"defines it")
        operands = [results[i] for i in decl.array_results] + given
        args = [v.ctypes.data if isinstance(v, np.ndarray) else v for v in operands]
        args.extend(operands[i].shape[axis] for i, axis in decl.dynamic_dim_sites.values())
        returned = function(*args)
        if decl.scalar_result:
            results[decl.scalar_index][...] = returned


def _masked(value):
    return np.ma.array(value.data, mask=value.unwritten)


def _extern_arg(name, param, value):
    if param is const:
        return int(value)
    if not isinstance(param, EpicTensorType):
        return value.require_written("argument").data[()]
    if param.mutable:
        if not value.data.flags.writeable:
            raise SimulationError(f"'{name}' requires writable storage")
        if not value.data.flags.c_contiguous:
            # A temporary can change layout. An input view must still write through to its caller.
            if not value.data.flags.owndata:
                raise SimulationError(f"'{name}' requires a contiguous array for the external C function")
            value.data = value.data.copy()
        value.unwritten = np.ma.nomask
        return value.data
    array = np.ascontiguousarray(value.data).view()
    array.flags.writeable = False
    return array
