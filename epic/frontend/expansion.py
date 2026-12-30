# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

import ast
import inspect

from ..errors import CompileError
from ..type_system import List
from .annotations import positional_parameters


def source_tree(func) -> ast.FunctionDef:
    if not inspect.isfunction(func) or func.__name__ == "<lambda>":
        raise TypeError(f"Epic requires a named function, got {type(func).__name__}")
    lines, first_line = inspect.getsourcelines(func)
    # Preserve indentation inside strings and continued expressions of nested functions.
    if lines[0][0].isspace():
        lines.insert(0, "if True:\n")
        first_line -= 1
    source = "\n" * (first_line - 1) + "".join(lines)
    root = ast.parse(source, filename=func.__code__.co_filename).body[0]
    tree = root.body[0] if isinstance(root, ast.If) else root
    if not isinstance(tree, ast.FunctionDef):
        raise CompileError("Epic requires a synchronous function", tree)
    return tree


def _body_names(tree):
    result = tree.body[-1]
    if not isinstance(result, ast.Return) or result.value is None:
        raise CompileError(f"'{tree.name}' needs a final return value", tree)
    for node in ast.walk(ast.Module(tree.body, [])):
        if isinstance(node, ast.Return) and node is not result:
            raise CompileError("Only a final return is supported", node)
        if isinstance(node, ast.Name):
            yield node


def _rename(node, bindings, stores=None):
    # Copy and rename together. Each expansion needs distinct statement and expression nodes.
    if isinstance(node, list):
        return [_rename(item, bindings, stores) for item in node]
    if isinstance(node, ast.Name):
        if stores is not None and isinstance(node.ctx, ast.Store):
            stores.add(node.id)
        return ast.copy_location(ast.Name(bindings.get(node.id, node.id), node.ctx), node)
    if isinstance(node, ast.AST):
        fields = {key: _rename(value, bindings, stores) for key, value in ast.iter_fields(node)}
        return ast.copy_location(type(node)(**fields), node)
    return node


def inline(func):
    """Analyze the helper once. Each expansion renames its own copy of the body."""
    tree = source_tree(func)
    args = positional_parameters(tree)
    if tree.args.defaults:
        raise CompileError(f"Inline helper '{tree.name}' requires matching positional arguments", tree)
    if tree.returns or any(a.annotation for a in args):
        raise CompileError(f"Inline helper '{tree.name}' must omit signature annotations", tree)
    params = [arg.arg for arg in args]
    local, used = set(), set()
    for node in _body_names(tree):
        used.add(node.id)
        if isinstance(node.ctx, ast.Store):
            local.add(node.id)
    if local.intersection(params):
        raise CompileError(f"Inline helper '{tree.name}' rebinds a parameter", tree)
    free = used - local - set(params)
    func._epic_inline = tree.body, params, sorted(local), free
    return func


class _Inline(ast.NodeTransformer):
    def __init__(self, func):
        self.scope = func.__globals__
        self.locals = set(func.__code__.co_varnames)
        self.used = self.locals | set(func.__code__.co_names)
        self.active = []

    def helper(self, name):
        obj = self.scope.get(name)
        if name not in self.locals and inspect.isfunction(obj) and hasattr(obj, '_epic_inline'):
            return obj

    def _fresh(self, name):
        while name in self.used or name in self.scope:
            name += '_'
        self.used.add(name)
        return name

    def visit_Call(self, node):
        if isinstance(node.func, ast.Name) and self.helper(node.func.id):
            raise CompileError("Assign or return the inline call directly", node)
        return self.generic_visit(node)

    def visit_Assign(self, stmt):
        match stmt.value:
            case ast.Call(ast.Name(name)) as call if func := self.helper(name):
                template, params, local, free = func._epic_inline
            case _:
                return self.generic_visit(stmt)

        if func in self.active:
            raise CompileError(f"Recursive inline call to '{name}'", call)
        if func.__globals__ is not self.scope or func.__closure__:
            raise CompileError(f"Inline helper '{name}' must be defined in the same module", call)
        if call.keywords or len(params) != len(call.args):
            raise CompileError(f"Inline helper '{name}' requires matching positional arguments", call)
        if free & self.locals:
            raise CompileError(f"Inline helper '{name}' captures a local name", call)
        self.used.update(free)
        names = {key: self._fresh(key) for key in local}
        prefix = []
        for param, arg in zip(params, call.args):
            if isinstance(arg, ast.Name):
                names[param] = arg.id
            else:
                names[param] = self._fresh(param)
                target = ast.copy_location(ast.Name(names[param], ast.Store()), arg)
                prefix.append(ast.copy_location(ast.Assign([target], arg), arg))
        *body, result = _rename(template, names)
        stmt.value = result.value
        self.active.append(func)
        block = self.visit(ast.Module([*prefix, *body, stmt], [])).body
        self.active.pop()
        return block

    visit_AnnAssign = visit_Assign
    visit_Return = visit_Assign


def _loop_bindings(loop, groups):
    match loop:
        case ast.For(ast.Name() as target, ast.Name() as source, _, []):
            targets, sources = [target], [source]
        case ast.For(ast.Tuple(targets), ast.Call(ast.Name("zip"), sources, []), _, []):
            pass
        case _:
            raise CompileError("Iterate over a List parameter or zip of List parameters", loop)
    if not sources or len(targets) != len(sources):
        raise CompileError("Expected one distinct loop variable per List", loop)
    aliases, members = {}, {}
    count = None
    for target, source in zip(targets, sources):
        if not isinstance(source, ast.Name) or source.id not in groups:
            raise CompileError("Expected List parameters in zip", loop)
        if not isinstance(target, ast.Name) or target.id in aliases:
            raise CompileError("Expected one distinct loop variable per List", loop)
        group = groups[source.id]
        if count is not None and len(group) != count:
            raise CompileError("Zipped Lists must have the same length", loop)
        count = len(group)
        # One body uses the first member's name. The builder binds it to each member in turn.
        aliases[target.id] = group[0]
        members[group[0]] = group
    return aliases, members, count


def list_loop(tree, signature):
    params = signature.parameters.keys() | signature.const_params.keys()
    match tree.body:
        case [*prelude, ast.Assign([ast.Name(output)], ast.List([])), ast.For() as loop,
              ast.Return(ast.Call(ast.Name("tuple"), [ast.Name(name)], []))] if name == output:
            pass
        case _:
            raise CompileError("Collect List results in an empty list and return tuple(outputs)", tree)

    aliases, members, count = _loop_bindings(loop, signature.groups)
    stored = set()
    loop = _rename(loop, aliases, stored)
    if output in params or stored & (params | {output}):
        raise CompileError("List loops cannot rebind parameters or the output list", loop)
    last = loop.body[-1]
    match last:
        case ast.Expr(ast.Call(ast.Attribute(ast.Name(name) as dest, "append"), [value], [])) if name == output:
            dest.ctx = ast.Store()
            loop.body[-1] = ast.copy_location(ast.Assign([dest], value), last)
        case _:
            raise CompileError(f"End the List loop with {output}.append(value)", last)
    if signature.declared_results and len(signature.declared_results) != count:
        raise CompileError("Result length does not match the List loop", tree.body[-1])
    return prelude, loop, members, output


def expand_lists(tree, types, results):
    if not any(isinstance(t, List) for t in types.values()):
        if any(isinstance(t, List) for t in results):
            raise CompileError("A List result requires a List parameter", tree)
        return types, results, {}
    params = {arg.arg for arg in tree.args.args}
    used = params | {n.id for n in _body_names(tree)}

    inputs, groups = {}, {}
    for name, t in types.items():
        if isinstance(t, List):
            members = tuple(f"{name}_{i}" for i in range(t.count))
            if used.intersection(members):
                raise CompileError(f"Expanded names for '{name}' conflict with existing names", tree)
            groups[name] = members
            inputs.update(dict.fromkeys(members, t.element))
        else:
            inputs[name] = t
    if len(results) == 1 and isinstance(results[0], List):
        results = [results[0].element] * results[0].count
    return inputs, results, groups


def function_ast(func):
    tree = source_tree(func)
    expand = _Inline(func)
    if any(map(expand.helper, func.__code__.co_names)):
        tree.body = expand.visit(ast.Module(tree.body, [])).body
    return tree
