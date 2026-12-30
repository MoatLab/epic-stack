# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

from epic._mlir import ir
from epic._mlir.dialects import arith, cf, epic, linalg, scf, tensor

from ..frontend.ir import Interpreter
from . import calls, mlir_builder, subscripts, tensor_ops
from .mlir_types import mlir_scalar_type, value_type


class Lowering(Interpreter):
    def __init__(self, entry):
        super().__init__()
        self.entry = entry
        self.lock_id = 0

    def local(self, value, operand):
        if not value.is_tensor or operand.type.encoding is None:
            return operand
        dest = tensor.empty(self.shape(value), operand.type.element_type)
        return linalg.copy(operand, outs=[dest])

    def yields(self, block, args=()):
        return list(map(self.local, block.results, self.run(block, args)))

    def constant(self, value):
        with ir.InsertionPoint.at_block_begin(self.entry):
            return mlir_builder.constant(mlir_scalar_type(value.dtype), value.literal)

    def execute(self, op, args):
        name, attrs = op.name, op.attrs
        if name == 'if':
            return self.branch(op, *args, **attrs)
        if name in ('range', 'tiles'):
            return self.loop(args, **attrs)
        if name == 'external':
            decl = attrs['decl']
            inputs = list(args)
            for i in decl.mutable_param_indices:
                inputs[i] = self.local(op.args[i], args[i])
            return calls.call_extern(op, inputs, decl, self.shape)
        if name == 'lock_begin':
            source, original = args
            return epic.lock_begin(source.type, self.lock_id, original.arg_number, source=source)
        if name == 'lock_end':
            epic.lock_end(self.lock_id, list(args))
            self.lock_id += 1
            return
        if name == 'require':
            return cf.AssertOp(args[0], attrs['text'])
        if name in ('compact', 'nonzero'):
            return tensor_ops.compact(op, args, self.shape(op.args[0]))
        result = op.result
        sizes = self.shape(result)
        elem = mlir_scalar_type(result.dtype)
        match name:
            case 'empty':
                return tensor.empty(sizes, elem)
            case 'fill':
                return linalg.fill(args[0], outs=[tensor.empty(sizes, elem)])
            case 'list':
                output = tensor.empty(sizes, elem)
                for i, arg in enumerate(args):
                    output = tensor.insert(arg, output, [arith.ConstantOp.create_index(i)])
                return output
            case 'snapshot':
                return args[0]
            case 'write':
                return subscripts.access(self.local(result, args[0]), self.parts(attrs['parts']), op.args[1], args[1])
            case 'overwrite':
                store = linalg.copy if op.args[1].is_tensor else linalg.fill
                dest = args[0] if args[0].type.encoding is None else tensor.empty(sizes, elem)
                return store(args[1], outs=[dest])
            case 'read':
                return subscripts.access(args[0], self.parts(attrs['parts']), result)
            case 'gather':
                output = tensor.empty(sizes, elem)
                return epic.gather(output.type, *args, output)
            case 'tile_length':
                return tensor.dim(args[0], arith.ConstantOp.create_index(0))
            case 'clamp':
                return subscripts.clamp(args[0], self.size(attrs['total']), self.size(attrs['size']))
            case 'prefix_size':
                return subscripts.prefix_size(*args)
            case 'matmul':
                kernel = getattr(linalg, attrs['kind'])
                return kernel(*args, outs=[tensor_ops.filled(sizes, elem, 0)])
            case 'transpose':
                return linalg.transpose(*args, outs=[tensor.empty(sizes, elem)], permutation=attrs['perm']).results[0]
            case 'reshape':
                return tensor_ops.reshape(*args, sizes, attrs['groups'])
            case 'conv2d':
                return tensor_ops.conv2d(*args, sizes, **attrs)
            case 'pooling':
                window = [attrs['window']] * 2
                output = tensor_ops.filled(sizes, elem, attrs['initial'])
                return linalg.pooling_nhwc_max(*args, tensor.empty(window, elem), outs=[output], strides=window)
            case 'reduce':
                return tensor_ops.reduce(op, args[0], self.shape(op.args[0]), sizes, **attrs)
        return mlir_builder.elementwise(op, args, elem, sizes)

    def branch(self, op, test, then, otherwise, condition=None):
        if condition:
            test = epic.cond_key(test, condition)
        has_else = bool(op.results or otherwise.ops)
        branch = scf.IfOp(test, [value_type(v) for v in op.results], has_else=has_else)
        with ir.InsertionPoint(branch.then_block):
            scf.YieldOp(self.yields(then))
        if has_else:
            with ir.InsertionPoint(branch.else_block):
                scf.YieldOp(self.yields(otherwise))
        values = []
        for value, result in zip(op.results, branch.results):
            sizes = [self.operand(d) for d in value.shape or () if not isinstance(d, int)]
            values.append(epic.tie_dims(result, sizes) if sizes else result)
        return tuple(values)

    def loop(self, args, body, rows=None):
        bounds = 3 if rows is None else 1
        inits = list(map(self.local, body.args[1:], args[bounds:]))
        if rows is None:
            loop = scf.ForOp(*args[:bounds], inits)
            induction, first, terminate = loop.induction_variable, 1, scf.YieldOp
        else:
            loop = epic.StreamOp([v.type for v in inits], args[0], windows=[], iter_inits=inits,
                                 packs=[], dim=0, logical_len=rows)
            induction, first = epic.add_stream_body(loop.operation)
            terminate = epic.yield_
        block = loop.regions[0].blocks[0]
        with ir.InsertionPoint(block):
            terminate(self.yields(body, [induction, *list(block.arguments)[first:]]))
        return tuple(loop.results)
