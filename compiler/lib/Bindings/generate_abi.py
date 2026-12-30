# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

import subprocess
import sys
from pathlib import Path

from clang.cindex import CursorKind, Diagnostic, Index, TypeKind

RECORDS = {"ReplayHeader", "ReplayBatch", "ReplayFile", "ReplayWorker", "ReplayOp", "SrEntryDesc", "ProgCallStats"}
SOURCE = """
#include "host/host.h"
#include "epic_cache.h"
#include "epic_replay.h"
#include "epic_timing.h"

enum {
    ABI_REPLAY_MAGIC = REPLAY_MAGIC,
    ABI_REPLAY_BATCH_MAGIC = REPLAY_BATCH_MAGIC,
    ABI_REPLAY_DATA_ALIGN = REPLAY_DATA_ALIGN,
    ABI_EPIC_TIMING_VERSION = EPIC_TIMING_VERSION,
    ABI_EPIC_MEMORY_SLM = EPIC_MEMORY_SLM,
    ABI_FLASH_PAGE_BYTES = FLASH_PAGE_BYTES
};
"""


def dtype(t):
    if t.kind == TypeKind.RECORD:
        fields = list(t.get_fields())
        if any(f.is_bitfield() for f in fields):
            raise ValueError(f"bit fields in {t.spelling}")
        return dict(names=[f.spelling for f in fields], formats=[dtype(f.type.get_canonical()) for f in fields],
                    offsets=[f.get_field_offsetof() // 8 for f in fields], itemsize=t.get_size())
    if t.kind == TypeKind.CONSTANTARRAY:
        return dtype(t.element_type), (t.element_count,)
    if t.kind in (TypeKind.INT, TypeKind.LONG, TypeKind.LONGLONG, TypeKind.SHORT, TypeKind.SCHAR):
        return f"i{t.get_size()}"
    if t.kind in (TypeKind.UINT, TypeKind.ULONG, TypeKind.ULONGLONG, TypeKind.USHORT, TypeKind.UCHAR):
        return f"u{t.get_size()}"
    raise ValueError(t.spelling)


def ctype(t):
    if t.kind == TypeKind.CHAR_S:
        return "ctypes.c_char"
    if t.kind == TypeKind.VOID:
        return "None"
    if t.kind == TypeKind.POINTER:
        return "ctypes.c_char_p" if t.get_pointee().kind == TypeKind.CHAR_S else "ctypes.c_void_p"
    return f"ctypes.c_{'u' if dtype(t)[0] == 'u' else ''}int{8 * t.get_size()}"


def generate(unit, out):
    print("import ctypes\nimport numpy as np\n", file=out)
    groups = {"epic_csd.h": "host", "epic_cache.h": "cache", "host.h": "inproc"}
    functions = {name: [] for name in groups.values()}
    for decl in unit.cursor.get_children():
        if decl.kind == CursorKind.ENUM_DECL:
            for constant in decl.get_children():
                if constant.spelling.startswith(("EPIC_UNIT_", "EPIC_CALL_", "REPLAY_", "ABI_")):
                    print(f"{constant.spelling.removeprefix('ABI_')} = {constant.enum_value}", file=out)
        elif decl.kind == CursorKind.TYPEDEF_DECL and decl.spelling in RECORDS:
            print(f"{decl.spelling} = np.dtype({dtype(decl.type.get_canonical())!r})", file=out)
        elif decl.kind == CursorKind.TYPEDEF_DECL and decl.spelling == "EpicCsdFile":
            fields = (f"({f.spelling!r}, {ctype(f.type.get_canonical())})" for f in decl.type.get_canonical().get_fields())
            print(f"\nclass {decl.spelling}(ctypes.Structure):\n    _fields_ = [{', '.join(fields)}]\n", file=out)
        elif decl.kind == CursorKind.FUNCTION_DECL and not decl.is_definition():
            group = groups.get(Path(decl.location.file.name).name)
            if group and (group != "inproc" or decl.spelling == "epic_host_flash_array"):
                functions[group].append(decl)
    for name, declarations in functions.items():
        print(f"\n\ndef bind_{name}(lib):", file=out)
        for fn in declarations:
            types = (arg.type.get_canonical() for arg in fn.get_arguments())
            args = ", ".join(map(ctype, types))
            print(f"    lib.{fn.spelling}.restype = {ctype(fn.result_type.get_canonical())}", file=out)
            print(f"    lib.{fn.spelling}.argtypes = [{args}]", file=out)


def main(cc, output):
    builtin = subprocess.check_output([cc, "-print-file-name=include"], text=True).strip()
    args = ["-isystem", builtin, "-Iruntime", "-Iruntime/include", "-Iworkloads/lib"]
    unit = Index.create().parse("abi.c", args, unsaved_files=[("abi.c", SOURCE)])
    for diagnostic in unit.diagnostics:
        if diagnostic.severity >= Diagnostic.Error:
            sys.exit(str(diagnostic))
    with open(output, "w") as out:
        generate(unit, out)
    headers = {str(Path(item.include.name).resolve()) for item in unit.get_includes()}
    Path(output + ".d").write_text(f"{output}: {' '.join(sorted(headers))}\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
