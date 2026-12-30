# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

import ast
from contextlib import contextmanager
from typing import Iterator, Sequence


class EpicError(Exception):
    """The user's program, its arguments, a file or tool a request names, or the device it runs
    on fails. A fault of the compiler itself is not one."""


class CompileError(EpicError):
    """The compiler rejects the user's program. `line` is the source line the error is about:
    of `node` where the raise site holds one, otherwise of the innermost locate_errors around it.
    `phase` is the one that rejected the program, `detail` its diagnostic, and `results` those of
    the phases that ran."""

    def __init__(self, message: str, node: ast.AST | None = None, *, phase=None,
                 detail: str = "", results: Sequence = ()):
        super().__init__(message)
        self.message = message
        self.line = getattr(node, 'lineno', None)
        self.phase = phase
        self.detail = detail
        self.results = results

    def __str__(self) -> str:
        return self.message if self.line is None else f"{self.message} (line {self.line})"


class DriverError(EpicError):
    """The request, a file it names or a tool fails. `results` are those of the phases that
    ran."""

    def __init__(self, message: str, results: Sequence = ()):
        super().__init__(message)
        self.results = results


class DeviceError(EpicError):
    pass


class SimulationError(EpicError):
    """The program fails on these arguments. `line` is that of the statement that failed, None
    for an error outside the body."""

    def __init__(self, msg, line=None):
        super().__init__(msg)
        self.line = line


COMPILE_ERRORS = (CompileError, DriverError)


class CompilerFault(Exception):
    def __init__(self, message: str, detail: str = ""):
        super().__init__(message)
        self.detail = detail


@contextmanager
def locate_errors(node: ast.AST) -> Iterator[None]:
    try:
        yield
    except CompileError as error:
        if error.line is None:
            error.line = getattr(node, 'lineno', None)
        raise
