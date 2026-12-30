# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

import ast

from ..errors import CompileError


def check_definitions(body, defined, mutable, carried=(), held=()):
    for stmt in body:
        node, writes = stmt.node, stmt.writes
        if stmt.locks:
            if held:
                raise CompileError("a 'with epic.lock(...)' block inside another one", node)
            defined = check_definitions(stmt.body, defined, mutable, carried, stmt.locks)
            continue
        for read, needs_value in stmt.reads.items():
            name = read.id
            if held and name in mutable and name not in held and (needs_value or name in writes):
                raise CompileError(f"the .mut() parameter '{name}' is taken inside a "
                                   f"'with epic.lock({', '.join(held)})' block that does not lock it", node)
            if name not in defined:
                raise CompileError(f"'{name}' is used before it is defined on all paths", node)
            if needs_value and not defined[name]:
                raise CompileError(f"'{name}' is read at line {read.lineno}. It is declared without a "
                                   f"value, and nothing writes it before that read", node)
        if isinstance(node, ast.If):
            joined = carried + stmt.carried
            left = check_definitions(stmt.body, defined.copy(), mutable, joined, held)
            right = check_definitions(stmt.orelse, defined, mutable, joined, held)
            # A binding must exist on both paths. A write on either path suffices.
            defined = {name: left[name] or right[name] for name in left.keys() & right}
        elif isinstance(node, ast.For):
            if stmt.group_result:
                check_definitions(stmt.body, defined, mutable, stmt.carried)
                continue
            name = node.target.id
            if name in defined or name in writes:
                where = f"at line {writes[name].lineno}, in its body" if name in writes else "before it"
                raise CompileError(f"'{name}' is the variable of the loop at line {node.lineno} "
                                   f"and is assigned {where}", node)
            defined.update(dict.fromkeys(defined.keys() & writes, True))
            check_definitions(stmt.body, defined | {name: True}, mutable, carried + stmt.carried, held)
        else:
            stmt.carried = tuple(name for name in writes if name in carried)
            initialized = not (isinstance(node, ast.AnnAssign) and node.value is None)
            defined.update(dict.fromkeys(writes, initialized))
    return defined


def live_in(body, live, mutated=frozenset()):
    for stmt in reversed(body):
        node = stmt.node
        needed = live
        if isinstance(node, ast.For):
            entry, changes = live_in(stmt.body, live, mutated)
            # A read before the first rebind can use the previous iteration's value.
            if (entry - live).intersection(stmt.writes) or changes - mutated:
                live_in(stmt.body, live | entry, mutated | changes)
            live = live | entry
            if not stmt.group_result:
                live.discard(node.target.id)
            needed = live
            mutated = mutated | changes
        elif isinstance(node, ast.If):
            left, left_mutated = live_in(stmt.body, live, mutated)
            right, right_mutated = live_in(stmt.orelse, live, mutated)
            live, mutated = left | right, left_mutated | right_mutated
        elif isinstance(node, ast.With):
            live, mutated = live_in(stmt.body, live, mutated)
        else:
            stmt.mutated_after = mutated
            live = live.difference(stmt.writes)
            changes = {name for name, target in stmt.writes.items() if not isinstance(target, ast.Name)}
            mutated = mutated.difference(stmt.writes) | changes
        if isinstance(node, (ast.If, ast.For, ast.With)):
            stmt.carried = stmt.locks + tuple(name for name in stmt.writes
                                               if name in needed and name not in stmt.locks)
        live = live | {read.id for read in stmt.reads}
    return live, mutated
