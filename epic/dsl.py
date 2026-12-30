# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

from functools import partial, wraps

from .driver.pipeline import FRONTEND_PHASE
from .errors import CompileError
from .frontend.builtins import FUNCTIONS
from .frontend.expansion import inline
from .frontend.extern import extern
from .frontend.ir import Program
from .frontend.parser import parse_function
from .type_system import DynamicDimSymbol as dynamic_dim


globals().update(FUNCTIONS)


def offload(func=None, *, sources=(), cc="cc"):
    """Check a DSL function once and execute direct calls with NumPy."""
    if func is None:
        return partial(offload, sources=sources, cc=cc)
    if isinstance(getattr(func, "program", None), Program):
        return func
    try:
        program = parse_function(func)
    except CompileError as error:
        error.phase, error.detail = FRONTEND_PHASE, str(error)
        raise
    program.sources, program.cc = sources, cc

    @wraps(func)
    def invoke(*args, **named):
        from .interpretation.execute import call
        return call(program, args, named)

    invoke.program = program
    return invoke


__all__ = ["offload", "inline", "dynamic_dim", "extern", *FUNCTIONS]
