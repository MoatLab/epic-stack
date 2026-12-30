# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

import ast
from dataclasses import dataclass, field

from ..errors import CompileError, locate_errors
from ..type_system import EpicDataType, EpicTensorType
from . import dataflow, expressions
from .annotations import LOCAL, is_none_literal, read_annotation
from .builtins import FUNCTIONS, BuiltinCall, check_loop, lock_names
from .expansion import list_loop
from .extern import ExternCall

_MAX_NESTING = 2


@dataclass(slots=True)
class Statement:
    node: ast.stmt
    body: tuple["Statement", ...] = ()
    orelse: tuple["Statement", ...] = ()
    group_result: str | None = None
    targets: tuple[ast.Name | ast.Subscript, ...] = ()
    unpack: bool = False
    writes: dict[str, ast.expr] = field(default_factory=dict)
    mutated_after: frozenset[str] = frozenset()
    reads: dict[ast.Name, bool] = field(default_factory=dict)
    carried: tuple[str, ...] = ()
    locks: tuple[str, ...] = ()


def bind_return(stmt, signature):
    if not isinstance(stmt, ast.Return) or stmt.value is None:
        return ()
    results = []
    values = stmt.value.elts if isinstance(stmt.value, ast.Tuple) else (stmt.value,)
    handles = set()
    for i, value in enumerate(values):
        if isinstance(value, ast.Attribute) and value.attr == 'ref':
            handles.add(i)
            value = value.value
        if is_none_literal(value) and signature.optional_result is None:
            raise CompileError("return None requires Optional return type", stmt)
        results.append(value)
    signature.handles = frozenset(handles)
    return results


class Bindings:
    def __init__(self, tree, scope, signature):
        self.tree = tree
        self.signature = signature
        self.globals = scope
        self.declared = {name: signature.inputs[name] for name in signature.mut_params}
        self.none_assigned = set()
        self.externs = {}
        self.expressions = {}
        self.requirements = []

        # Locals shadow globals throughout the function, including before their first assignment.
        self.locals = set()
        if signature.groups:
            prelude, loop, self.members, output = list_loop(tree, signature)
            block = (*self.collect(prelude), Statement(loop, body=self.collect(loop.body), group_result=output))
            self.returns = ()
        else:
            self.members = {}
            self.returns = bind_return(tree.body[-1], signature)
            block = self.collect(tree.body)
        self.fixed_dims = {name for name, typ in signature.inputs.items()
                           if isinstance(typ, EpicDataType) and typ.is_integer} - self.locals
        parameters = signature.param_types.keys() | signature.const_params.keys()
        self.locals.update(parameters)
        writes = {}
        self.body = self.resolve(block, writes)
        updates = self.expand_members(signature.mut_params.keys() & writes)
        signature.updates = {name: i for name, i in signature.mut_params.items() if name in updates}
        if signature.declared_results and not self.members and not self.returns:
            raise CompileError(f"'{tree.name}' declares a result and has no return statement", tree.body[-1])
        dataflow.live_in(self.body, set(signature.mut_params))
        dataflow.check_definitions(self.body, dict.fromkeys(parameters, True), signature.mut_params)

    def expand_members(self, names):
        return {member for name in names for member in self.members.get(name, (name,))}

    def collect(self, body, depth=0):
        block = []
        for node in body:
            stmt = Statement(node)
            match node:
                case ast.Pass() | ast.Expr(ast.Constant(value=str())):
                    continue
                case ast.Assign() | ast.AnnAssign() | ast.AugAssign():
                    self.bind_assignment(stmt)
                case ast.For() | ast.If():
                    if depth == _MAX_NESTING:
                        construct = "Loop" if isinstance(node, ast.For) else "Control flow"
                        raise CompileError(f"{construct} nesting depth exceeds maximum ({_MAX_NESTING})", node)
                    if isinstance(node, ast.For) and isinstance(node.target, ast.Name):
                        self.bind_local(node.target)
                    stmt.body = self.collect(node.body, depth + 1)
                    stmt.orelse = self.collect(node.orelse, depth + 1)
                case ast.With():
                    stmt.body = self.collect(node.body, depth)
                case ast.Return() if node is not self.tree.body[-1]:
                    raise CompileError("'return' is only allowed as the final top-level statement of the function body", node)
                case ast.Break() | ast.Continue() | ast.While() | ast.Assert():
                    raise CompileError(f"'{type(node).__name__.lower()}' is not supported in Epic DSL", node)
            block.append(stmt)
        return tuple(block)

    def bind_local(self, target):
        expressions.check_reserved_name(target.id, target)
        self.locals.add(target.id)

    def resolve(self, block, writes):
        body = []
        for stmt in block:
            with locate_errors(stmt.node):
                if not stmt.group_result and not self.resolve_statement(stmt):
                    continue
                if stmt.body:
                    stmt.body = self.resolve(stmt.body, stmt.writes)
                if stmt.orelse:
                    stmt.orelse = self.resolve(stmt.orelse, stmt.writes)
            writes.update(stmt.writes)
            body.append(stmt)
        return tuple(body)

    def resolved(self, node):
        return self.expressions.get(node, node)

    def number(self, node):
        value = self.expressions.get(node)
        return value if type(value) in (int, float) else None

    def bind_target(self, stmt, target):
        if isinstance(target, ast.Subscript):
            if not isinstance(target.value, ast.Name):
                raise CompileError(f"'{ast.unparse(target)}' writes part of an expression; "
                                   "a write takes a name and one subscript", target)
            name = target.value.id
            self.check_write(name, stmt)
            return name
        if not isinstance(target, ast.Name):
            raise CompileError(f"Unsupported assignment target: {ast.dump(target)}", target)
        self.bind_local(target)
        name = target.id
        if name in self.signature.const_params or name in self.signature.symbolic_dim_params:
            raise CompileError(f"'{name}' is a const parameter or a dimension size of the program", stmt)
        if name in self.signature.mut_params:
            raise CompileError(f"'{name}' is a .mut() parameter, and `{name} = e` would leave the "
                               f"caller's object unwritten", stmt)
        if is_none_literal(stmt.value):
            self.none_assigned.add(name)
        return name

    def check_write(self, name, node):
        if name in self.signature.param_types and name not in self.signature.mut_params:
            raise CompileError(f"'{name}' is a parameter without .mut(), and a write of it does "
                               f"not reach the caller", node)

    def resolve_statement(self, stmt):
        source = stmt.node
        external = None
        for node, expr in expressions.bind_calls(source, stmt, self):
            match expr:
                case BuiltinCall('require', (test,)):
                    if external is not None:
                        raise CompileError("epic.require() cannot call an external function", external)
                    self.requirements.append(test)
                    return False
                case ExternCall(decl) as call:
                    external = node
                    if decl.name not in self.externs:
                        with locate_errors(node):
                            decl.check_name(self.tree.name)
                    earlier = self.externs.setdefault(decl.name, decl)
                    if earlier != decl:
                        raise CompileError(f"the program calls two different externs named '{decl.name}': "
                                           f"{earlier.origin} and {decl.origin}", node)
                    for name in call.written_names:
                        self.check_write(name, node)
                        stmt.writes[name] = node

        if isinstance(source, ast.AnnAssign):
            self.declare_local(source)
        elif isinstance(source, ast.For):
            if source.orelse:
                raise CompileError("'else' on a 'for' is not supported in Epic DSL")
            check_loop(source, self.resolved(source.iter))
        elif isinstance(source, ast.With):
            stmt.locks = lock_names(source, self)
        return True

    def bind_assignment(self, stmt):
        node = stmt.node
        if isinstance(node, ast.Assign):
            if len(node.targets) != 1:
                raise CompileError("Multiple target assignment not allowed", node)
            target, = node.targets
        else:
            target = node.target
        if isinstance(node, ast.AugAssign) and isinstance(target, ast.Name):
            stmt.reads[target] = True
            if target.id in self.signature.mut_params:
                target = ast.copy_location(ast.Subscript(target, ast.Constant(Ellipsis), ast.Store()), target)
        stmt.unpack = isinstance(target, ast.Tuple) and bool(target.elts)
        if stmt.unpack and not isinstance(node.value, ast.Call):
            choices = ' or '.join(f'epic.{f.name}' for f in FUNCTIONS.values() if f.results > 1)
            raise CompileError(f"'{ast.unparse(node)}': a tuple target binds the results of "
                               f"{choices} or an external call", node)
        stmt.targets = tuple(target.elts) if stmt.unpack else (target,)
        stmt.writes = {self.bind_target(node, t): t for t in stmt.targets}

    def declare_local(self, stmt):
        if not isinstance(stmt.target, ast.Name):
            raise CompileError(f"'{ast.unparse(stmt.target)}' is annotated; annotate a name")
        name = stmt.target.id
        typ = read_annotation(stmt.annotation, LOCAL, f"Local '{name}'", self.globals,
                              constants=self.signature.const_params, scalar_dims=self.fixed_dims)
        if isinstance(typ, EpicTensorType):
            unknown = set(typ.symbolic_axes.values()) - self.fixed_dims - self.signature.symbolic_dim_params
            if unknown:
                raise CompileError(f"Local '{name}' uses dimension '{min(unknown)}', which is not in the signature")
        if stmt.value is None and isinstance(typ, EpicDataType):
            raise CompileError(f"Local '{name}' declares a scalar with no value")
        if name in self.signature.param_types or self.declared.setdefault(name, typ) != typ:
            raise CompileError(f"'{name}' is declared twice")
