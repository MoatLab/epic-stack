# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

import ast
from copy import copy

from ..errors import CompileError, locate_errors
from ..type_system import DTYPE_MAP, EpicDataType, Signedness, bool_, index_
from . import assignment, operators, subscripts
from .annotations import is_none_literal
from .builtins import BuiltinCall
from .extern import ExternCall
from .ir import Block, Operation, Value
from .type_rules import check_conversion, check_tensor, common_dtype, literal_dtype


def parts(value):
    return value if isinstance(value, tuple) else (value,)


class Builder:
    def __init__(self, bindings):
        self.bindings = bindings
        self.signature = bindings.signature
        self.tree = bindings.tree
        self.scalars = {}
        self.definitions = {}
        self.env = {name: Value(index_, name=name, at_dispatch=True)
                    for name in self.signature.symbolic_dim_params}
        for name, typ in self.signature.inputs.items():
            self.env[name] = self.typed(typ, name)
        self.objects = {name: self.env[name] for name in self.signature.mut_params}
        self.block = Block(self.outputs(self.signature.param_types))

    def typed(self, typ, name=None):
        if isinstance(typ, EpicDataType):
            return Value(typ, name=name, at_dispatch=name is not None)
        shape = tuple(self.index(d) if isinstance(d, Value) else d for d in typ.shape_for(self.env))
        return Value(typ.dtype, shape, name=name)

    def emit(self, name, args, result=(), **attrs):
        self.block.ops.append(Operation(name, tuple(args), parts(result), attrs, self.line))
        return result

    def arithmetic(self, name, args, result, **attrs):
        # Equivalent integer expressions must name the same extent in this scope.
        if result.dtype.is_integer and not result.is_tensor:
            key = name, tuple(args), result.dtype, tuple(attrs.items())
            prior = self.scalars.setdefault(key, result)
            if prior is not result:
                return prior
            self.definitions[result] = name, args
        if not result.is_tensor:
            result.at_dispatch = all(v.at_dispatch for v in args)
        return self.emit(name, args, result, **attrs)

    def literal(self, n, dtype=None):
        weak = dtype is None and type(n) in (int, float)
        dtype = dtype or literal_dtype(n).storage
        value = Value(dtype, literal=n, weak=weak, at_dispatch=True)
        if dtype.is_float:
            return value
        return self.scalars.setdefault((dtype, n, weak), value)

    def cast(self, value, dtype):
        if value.dtype is dtype and not value.weak:
            return value
        if dtype is index_ and value.dtype.is_unsigned and value.dtype.bitwidth == 64:
            raise CompileError("a u64 value is used where an index is required; an index is a signed 64-bit count")
        if dtype is bool_:
            zero = self.literal(0, value.dtype)
            return self.arithmetic(ast.NotEq, [value, zero], Value(dtype, value.shape))
        if dtype is index_ and value.literal is not None:
            return self.literal(value.literal, dtype)
        base = value.buffer if value.is_tensor and dtype.storage == value.dtype.storage else None
        result = Value(dtype, value.shape, base=base)
        return self.arithmetic('cast', [value], result)

    def convert(self, value, dtype, label, *, exact=False):
        check_conversion(value, dtype, label, exact=exact)
        if value.weak:
            return self.literal(value.python_value, dtype)
        return self.cast(value, dtype)

    def index(self, value):
        if value.is_tensor or value.dtype.is_float:
            raise CompileError(f"An index requires an integer or boolean scalar, got {value.type}")
        if value.name and value.dtype.signedness is Signedness.SIGNED:
            self.signature.index_args.add(value.name)
        return self.cast(value, index_)

    def child(self):
        child = copy(self)
        child.env = self.env.copy()
        child.scalars = self.scalars.copy()
        child.block = Block(())
        return child

    def build(self):
        for test in self.bindings.requirements:
            self.line = test.lineno
            with locate_errors(test):
                self.require(test)
        self.statements(self.bindings.body)
        self.block.results += self.outputs(self.signature.updates)
        self.block.last_uses()
        return self.block

    def require(self, test):
        condition = self.bindings.resolved(test)
        if condition is True:
            return
        if condition is False:
            raise CompileError(f"Constraint violated at compile time: {ast.unparse(test)}")
        value = self.expr(test)
        if value.is_tensor or value.dtype is not bool_:
            raise CompileError(f"epic.require() got non-boolean: {ast.unparse(test)}")
        if not value.at_dispatch:
            raise CompileError("epic.require() depends on data read from a tensor or computed by a kernel")
        self.emit('require', [value], text=ast.unparse(test))

    def groups(self, stmt):
        members = self.bindings.members
        changed = stmt.carried
        shared = [name for name in changed if name not in members]
        arguments = {name: copy(self.env[name]) for name in members}
        child, _ = self.loop_body(stmt, arguments, shared)
        last = self.tree.body[-1]
        child.block.results = child.outputs([stmt.group_result, *changed])
        results = []
        for args in zip(*members.values(), strict=True):
            values = tuple(map(copy, child.block.results))
            item, *writes = self.emit('call', self.outputs([*args, *shared]), values, body=child.block)
            results.append(item)
            binding = dict(zip(members, args))
            for name, value in zip(changed, writes, strict=True):
                self.env[binding.get(name, name)] = value
        self.signature.index_args = self.bindings.expand_members(self.signature.index_args)
        self.block.return_line = last.lineno
        with locate_errors(last):
            self.block.results = self.checked_results(results)

    def statements(self, body):
        for stmt in body:
            self.line = stmt.node.lineno
            with locate_errors(stmt.node):
                self.statement(stmt)

    def statement(self, stmt):
        match stmt.node:
            case ast.Return() as node:
                self.block.return_line = self.line
                self.block.results = self.return_values(node)
            case ast.Assign() | ast.AnnAssign() | ast.AugAssign():
                assignment.assign(self, stmt)
            case ast.For() if stmt.group_result:
                self.groups(stmt)
            case ast.For() | ast.If():
                for name in stmt.carried:
                    value = self.env.get(name)
                    if name in self.bindings.none_assigned and isinstance(value, Value):
                        self.env[name] = assignment.optional(self, value, name)
                if isinstance(stmt.node, ast.If):
                    self.branch(stmt)
                else:
                    self.loop(stmt)
            case ast.With():
                for name in stmt.locks:
                    source = self.env[name]
                    self.env[name] = self.emit('lock_begin', [source, self.objects[name]], copy(source))
                self.statements(stmt.body)
                self.emit('lock_end', self.outputs(stmt.carried))
            case ast.Expr(expr):
                call = self.bindings.resolved(expr)
                if isinstance(call, ExternCall):
                    call.emit(self)
                else:
                    self.expr(expr)
            case _:
                raise CompileError(f"Unsupported Python construct: {type(stmt.node).__name__}")

    def return_values(self, stmt):
        tree, sig = self.tree, self.signature
        types, nodes = sig.declared_results, self.bindings.returns
        if sig.packed:
            return assignment.packed_return(self, self.bindings.resolved(nodes[0]))
        if sig.optional_result:
            if isinstance(stmt.value, ast.Tuple):
                raise CompileError(f"'{tree.name}' declares an Optional result and returns a tuple of {len(nodes)}")
            node, = nodes
            value = self.env.get(node.id) if isinstance(node, ast.Name) else None
            if isinstance(value, tuple):
                return value
            return assignment.optional(self, None if is_none_literal(node) else self.expr(node))
        if tree.returns is not None and len(nodes) != len(types):
            raise CompileError(f"'{tree.name}' declares {len(types)} results and returns {len(nodes)}")
        return self.checked_results(tuple(map(self.expr, nodes)))

    def checked_results(self, values):
        types = self.signature.declared_results
        for i in sorted(self.signature.handles):
            if not values[i].is_tensor:
                raise CompileError(f"result {i} is a .ref to {values[i].type}")
        if not types:
            return tuple(values)
        return tuple(assignment.returned(self, v, self.typed(t)) for v, t in zip(values, types, strict=True))

    def outputs(self, names):
        return tuple(v for name in names for v in parts(self.env[name]))

    def merge(self, other, names):
        results = {name: joined_value(name, self.env[name], other.env[name]) for name in names}
        for name, result in results.items():
            if isinstance(result, tuple):
                continue
            for side in (self, other):
                value = side.env[name]
                if value.dtype.storage != result.dtype.storage:
                    side.env[name] = side.convert(value, result.dtype, f"'{name}'")
                elif value.dtype is not result.dtype:
                    side.env[name] = side.cast(value, result.dtype)
        return results

    def branch(self, stmt):
        node, names = stmt.node, stmt.carried
        test = self.expr(node.test)
        if test.is_tensor or test.dtype is not bool_:
            raise CompileError(f"the condition '{ast.unparse(node.test)}' of an if is "
                               f"{test.type}, not a scalar bool")
        left, right = self.child(), self.child()
        left.statements(stmt.body)
        right.statements(stmt.orelse)
        self.env.update(left.merge(right, names))
        left.block.results = left.outputs(names)
        right.block.results = right.outputs(names)
        self.emit('if', [test], self.outputs(names), then=left.block, otherwise=right.block,
                  condition=ast.unparse(node.test))

    def bound(self, node):
        value = self.expr(node)
        if value.is_tensor or not value.dtype.is_integer:
            raise CompileError(f"Loop bound '{ast.unparse(node)}' requires an integer scalar, got {value.type}")
        if not value.at_dispatch:
            raise CompileError(f"Loop bound '{ast.unparse(node)}' is data-dependent")
        return self.index(value)

    def loop_body(self, stmt, arguments, carried, tile=None):
        while True:
            child = self.child()
            child.env.update(arguments)
            child.objects = self.objects | arguments
            for name in carried:
                value = self.env[name]
                args = tuple(Value(v.dtype, v.shape) for v in parts(value))
                child.env[name] = args if isinstance(value, tuple) else args[0]
            child.block.args = child.outputs((*arguments, *carried))
            if tile is not None:
                induction = child.block.args[0]
                length = child.emit('tile_length', [induction], Value(index_))
                induction.shape = (length, *tile.shape[1:])
            child.statements(stmt.body)
            initial = self.outputs(carried)
            results = self.merge(child, carried)
            if initial == self.outputs(carried):
                return child, results

    def loop(self, stmt):
        node, names = stmt.node, stmt.carried
        call = self.bindings.resolved(node.iter)
        if call.name == 'tiles':
            source = self.expr(call.args[0])
            if not source.shape:
                raise CompileError(f"epic.tiles() requires a ranked tensor, got {source.type}")
            bounds = [source]
            child, results = self.loop_body(stmt, {node.target.id: Value(source.dtype)}, names, source)
        else:
            bounds = [self.bound(arg) for arg in call.args]
            child, results = self.loop_body(stmt, {node.target.id: Value(index_)}, names)
        child.block.results = child.outputs(names)
        args = [*bounds, *self.outputs(names)]
        self.env.update(results)
        self.emit(call.name, args, self.outputs(names), body=child.block, **call.kwargs)

    def boolean(self, node, label, tensor=None):
        value = self.expr(node)
        if value.dtype is not bool_:
            raise CompileError(f"`{label}` takes bool operands, got element type "
                               f"'{value.dtype.name}' in '{ast.unparse(node)}'")
        if tensor is not None and value.is_tensor != tensor:
            raise CompileError(f"`{label}` over one scalar and one tensor operand has no rule")
        return value

    def logical(self, op, nodes, label, tensor=None):
        name = 'and' if isinstance(op, ast.And) else 'or'
        value = self.boolean(nodes[0], name, tensor)
        if len(nodes) == 1:
            return value
        if value.is_tensor:
            key = ast.BitAnd if name == 'and' else ast.BitOr
            for node in nodes[1:]:
                value = operators.elementwise(self, key, [value, self.boolean(node, name, True)], label)
            return value
        other = self.child()
        other.block.results = (other.logical(op, nodes[1:], label, False),)
        decided = self.child()
        decided.block.results = (decided.literal(name == 'or'),)
        then, otherwise = (other, decided) if name == 'and' else (decided, other)
        result = Value(bool_, at_dispatch=value.at_dispatch and other.block.results[0].at_dispatch)
        return self.emit('if', [value], result, then=then.block, otherwise=otherwise.block)

    def expr(self, node, target=None):
        with locate_errors(node):
            match self.bindings.resolved(node):
                case int() | float() as n:
                    return self.literal(n)
                case ExternCall() as call:
                    values = call.emit(self)
                    if values:
                        return values[0]
                case BuiltinCall(name, args, kwargs):
                    return operators.call(self, name, [self.expr(arg) for arg in args], kwargs)
                case ast.Name(name):
                    if name in self.env:
                        value = self.env[name]
                        if isinstance(value, tuple):
                            raise CompileError(f"'{name}' may be None here, and a name that may be None is "
                                               "assigned and returned alone")
                        return value
                    if not isinstance(DTYPE_MAP.get(name) or self.bindings.globals.get(name), EpicDataType):
                        raise CompileError(f"Undefined variable: {name}")
                case ast.Constant(value):
                    if value is None:
                        raise CompileError("'None' has no value, and one is required here")
                    raise CompileError(f"Unsupported constant type: {type(value)}")
                case ast.List(elems):
                    return assignment.make_list(self, elems, target)
                case ast.Subscript() as expr:
                    return subscripts.select(self, expr).read(self)
                case ast.BinOp(left, op, right) as expr:
                    return operators.binary(self, type(op), self.expr(left), self.expr(right),
                                            f"'{ast.unparse(expr)}'", (left, right))
                case ast.UnaryOp() as expr:
                    return operators.unary(self, expr)
                case ast.BoolOp(op, values):
                    return self.logical(op, values, f"'{ast.unparse(node)}'")
                case ast.Compare(left, ops, others):
                    label = f"'{ast.unparse(node)}'"
                    previous, result = self.expr(left), None
                    for op, other in zip(ops, others):
                        value = self.expr(other)
                        pair = operators.binary(self, type(op), previous, value, label, (left, other))
                        result = pair if result is None else operators.elementwise(self, ast.BitAnd, [result, pair], label)
                        left, previous = other, value
                    return result
                case ast.IfExp(test, body, other) as expr:
                    return operators.choose(self, self.expr(test), self.expr(body), self.expr(other), expr)
                case ast.Attribute(_, attr):
                    raise CompileError(f"Unsupported attribute '.{attr}'")
                case ast.NamedExpr():
                    raise CompileError("Walrus operator ':=' not supported in Epic DSL")
                case _:
                    raise CompileError(f"Unsupported Python construct: {type(node).__name__}")
            raise CompileError(f"'{ast.unparse(node)}' has no value, and one is required here")


def joined_value(name, a, b):
    if isinstance(a, tuple):
        return tuple(joined_value(name, x, y) for x, y in zip(a, b, strict=True))
    dtype = common_dtype(a, b, f"'{name}'")
    if dtype is not None and a.shape == b.shape:
        return Value(dtype, a.shape)
    if a.same_storage_type(b):
        check_tensor(b, a, f"The branches assign incompatible shapes to '{name}'")
    raise CompileError(f"'{name}' has incompatible branch types {a.type} and {b.type}")
