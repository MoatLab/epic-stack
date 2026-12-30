# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

import ast
import sys
from dataclasses import dataclass, field

from ..arithmetic import LIBM_FUNCTIONS
from ..errors import CompileError
from ..type_system import DTYPE_MAP, EpicDataType
from .type_rules import is_int_at_least, literal_dtype


@dataclass(frozen=True, slots=True)
class BuiltinCall:
    name: str
    args: tuple
    kwargs: dict = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Builtin:
    name: str
    arity: range = range(1, 2)
    expected: str = "1 argument"
    keywords: tuple[str, ...] = ()
    results: int = 1

    def __call__(self, *args, **kwargs):
        raise RuntimeError(f"epic.{self.name}() is a compile-time construct and cannot be called at runtime")

    def bind(self, call, args, stmt, bindings):
        name = self.name
        if name == 'reshape' and len(args) == 2 and isinstance(args[1], ast.List):
            args = [args[0], *args[1].elts]
        kwargs = {kw.arg: kw.value for kw in call.keywords}
        if None in kwargs:
            raise CompileError("**kwargs unpacking not supported in Epic DSL")
        unknown = sorted(kwargs.keys() - self.keywords)
        if unknown:
            raise CompileError(f"{name}() takes no keyword argument {', '.join(unknown)}; "
                               f"it takes {', '.join(self.keywords) or 'none'}")
        if len(args) not in self.arity:
            raise CompileError(f"{name}() expects {self.expected}, got {len(args)}")
        if name in ('min', 'max') and len(args) == 2 and kwargs:
            raise CompileError(f"{name}(a, b) takes no keyword arguments, got {', '.join(sorted(kwargs))}")
        self.check_results(call, stmt, bindings)
        for key, node in kwargs.items():
            kwargs[key] = _keyword(name, key, node, bindings)
        if name == 'cast':
            kwargs['dtype'] = _dtype(args[1], bindings, "The argument of .to()")
            args = args[:1]
        elif name == 'ones' and 'dtype' not in kwargs:
            raise CompileError("ones() requires dtype=")
        elif name == 'tiles' and 'rows' not in kwargs:
            raise CompileError("epic.tiles() requires rows=N")
        elif name == 'range':
            if len(args) == 1:
                args = [0, *args]
            if len(args) == 2:
                args = [*args, 1]
            elif not is_int_at_least(step := bindings.number(args[2]), 1):
                raise CompileError("epic.range() step must be a compile-time integer >= 1, "
                                   f"got {ast.unparse(args[2]) if step is None else step}")
        return BuiltinCall(name, tuple(args), kwargs)

    def check_results(self, call, stmt, bindings):
        name, count = self.name, self.results
        node = stmt.node
        if not count:
            if name == 'require':
                if not isinstance(node, ast.Expr) or call is not node.value:
                    raise CompileError(f"'{ast.unparse(call)}' has no value, and one is required here")
            elif name == 'lock':
                if not isinstance(node, ast.With) or not any(call is item.context_expr for item in node.items):
                    raise CompileError("epic.lock() is the context of a with statement, not a value")
            elif not isinstance(node, ast.For) or call is not node.iter:
                raise CompileError(f"epic.{name}() is the iterable of a for loop, not a value")
        elif stmt.unpack and node.value is call:
            if count == 1:
                raise CompileError(f"epic.{name}() has one result and cannot be unpacked", node)
            if len(stmt.targets) != count:
                raise CompileError(f"epic.{name}() has {count} results and '{ast.unparse(node.targets[0])}' names "
                                   f"{len(stmt.targets)}", node)
            for elem in stmt.targets:
                if not isinstance(elem, ast.Name):
                    raise CompileError(f"'{ast.unparse(elem)}': each result of epic.{name}() binds a name", elem)
        elif name == 'compact' and isinstance(node, ast.Return) and call in bindings.returns:
            if isinstance(node.value, ast.Tuple):
                raise CompileError(f"element {bindings.returns.index(call)} of the returned tuple is "
                                   f"{ast.unparse(call)}, which lowers to several results", call)
            bindings.signature.packed = True
        elif count > 1:
            form = "written as the expression of `return` or " if name == 'compact' else ""
            raise CompileError(f"epic.{name}() has several results and is {form}bound to one name each", call)


def _fixed(name, *params, **options):
    n = len(params)
    count = "1 argument" if n == 1 else f"{n} arguments"
    return Builtin(name, range(n, n + 1), f"{count} ({', '.join(params)})", **options)


_AXES = ('axis', 'keepdims')
_MINMAX = "1 argument to reduce a tensor, or 2 for the elementwise form"
_SHARED_BUILTINS = (
    Builtin('mean', keywords=_AXES), Builtin('sum', keywords=_AXES),
    Builtin('max', range(1, 3), _MINMAX, _AXES), Builtin('min', range(1, 3), _MINMAX, _AXES),
    Builtin('flatten'), *(Builtin(name) for name in LIBM_FUNCTIONS),
)
FUNCTIONS = {f.name: f for f in (
    *_SHARED_BUILTINS,
    Builtin('range', range(1, 4), "1 to 3 arguments (start, stop, step)", results=0),
    _fixed('tiles', 'tensor', keywords=('rows',), results=0),
    Builtin('lock', range(1, sys.maxsize), "at least 1 argument", results=0),
    Builtin('require', results=0),
    _fixed('compact', 'x', 'mask', results=3),
    _fixed('nonzero', 'mask', results=2),
    _fixed('conv2d', 'input', 'weight', keywords=('padding', 'stride')),
    Builtin('pooling', keywords=('window',)),
    Builtin('matmul', range(2, 3), "2 arguments"),
    _fixed('ones', 'size', keywords=('dtype',)),
    _fixed('ones_like', 'template', keywords=('dtype',)),
    _fixed('where', 'mask', 'x', 'y'),
    Builtin('transpose'), Builtin('length'),
)}
METHODS = {f.name: f for f in _SHARED_BUILTINS} | {
    'to': _fixed('cast', 'tensor', 'dtype'),
    'reshape': Builtin('reshape', range(2, sys.maxsize), "at least 2 arguments (tensor, dim1, ...)"),
}
PYTHON_BUILTINS = {'abs': Builtin('abs')}


def _dtype(node, bindings, label):
    offending = f"the expression {ast.unparse(node)}"
    if isinstance(node, ast.Name):
        if node.id in bindings.locals:
            offending = f"'{node.id}', which holds a run-time value"
        else:
            dtype = DTYPE_MAP.get(node.id) or bindings.globals.get(node.id)
            if isinstance(dtype, EpicDataType):
                return dtype
            offending = f"'{node.id}', which names no dtype. Known dtypes: {', '.join(DTYPE_MAP)}"
    raise CompileError(f"{label} must name a dtype known at compile time, got {offending}")


_KEYWORD_MINIMUM = {'rows': 1, 'padding': 0, 'stride': 1, 'window': 1}


def _keyword(name, key, node, bindings):
    if key == 'dtype':
        return _dtype(node, bindings, "Keyword 'dtype'")
    value = bindings.resolved(node)
    if type(value) not in (int, float, bool):
        value = node.value if isinstance(node, ast.Constant) else None
    if value is None and key != 'rows':
        raise CompileError(f"Keyword '{key}' must be a compile-time literal, "
                           f"got {type(node).__name__}: {ast.dump(node)}")
    if key == 'keepdims' and type(value) is not bool:
        raise CompileError(f"epic.{name}(): keepdims is True or False, got {value!r}")
    if (least := _KEYWORD_MINIMUM.get(key)) is not None:
        if not is_int_at_least(value, least):
            if key == 'rows':
                raise CompileError(f"epic.tiles() rows={ast.unparse(node)} is not a positive integer fixed at compile time")
            raise CompileError(f"{name}() {key} must be >= {least}, got {value!r}")
        literal_dtype(value)
    return value


def lock_names(stmt, bindings):
    if len(stmt.items) != 1 or stmt.items[0].optional_vars is not None:
        raise CompileError("a with statement takes one 'epic.lock(...)' and binds no name")
    context = stmt.items[0].context_expr
    call = bindings.resolved(context)
    if not isinstance(call, BuiltinCall) or call.name != 'lock':
        raise CompileError(f"'with {ast.unparse(context)}' is not a lock block")
    names = []
    for arg in call.args:
        name = arg.id if isinstance(arg, ast.Name) else ast.unparse(arg)
        if name not in bindings.signature.mut_params:
            raise CompileError(f"epic.lock({name}): '{name}' is not a .mut() "
                               f"parameter of the program, the only object with a mutex")
        if name in names:
            raise CompileError(f"epic.lock() names '{name}' twice")
        names.append(name)
    return tuple(names)


def check_loop(stmt, call):
    kind = call.name if isinstance(call, BuiltinCall) else None
    if kind not in ('range', 'tiles'):
        detail = f", not '{ast.unparse(stmt.iter.func)}'" if isinstance(stmt.iter, ast.Call) else ""
        raise CompileError("Only Epic loop constructs (range, tiles) are supported" + detail)
    if not isinstance(stmt.target, ast.Name):
        raise CompileError("epic.tiles() requires simple loop variable" if kind == 'tiles'
                           else "Only simple loop variables supported (e.g., 'i')")
