# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

import ctypes
import functools
import tempfile
from pathlib import Path

import numpy as np

from epic import RUNTIME_INCLUDE, WORKLOAD_LIB_DIR, _abi
from epic.frontend.extern import write_header
from epic.driver import toolchain
from workloads.embedding import row_cache_fill, row_cache_lookup

CACHE_SOURCES = (WORKLOAD_LIB_DIR / "epic_cache.c",)


@functools.cache
def cache_library():
    with tempfile.TemporaryDirectory(prefix="epic-cache-") as tmp:
        directory = Path(tmp)
        write_header([fn._epic_extern_decl for fn in (row_cache_lookup, row_cache_fill)], directory)
        path = toolchain.compile_shared("cc", CACHE_SOURCES, directory / "cache.so",
                                        [f"-I{directory}", f"-I{RUNTIME_INCLUDE}"])
        library = ctypes.CDLL(str(path))
    _abi.bind_cache(library)
    return library


def empty_cache(entries, row_bytes, *, lru=False):
    library = cache_library()
    cache = np.zeros(library.epic_cache_bytes(entries, row_bytes), np.int8)
    init = library.cache_init_lru if lru else library.cache_init
    init(cache.ctypes.data, entries, row_bytes, cache.size)
    return cache


def embedding(concurrent_calls, batch, bag, entries=0, table_pages=8192, *, batched=False, cached=False):
    if cached and entries <= 0:
        raise ValueError("cached embedding requires positive cache entries")
    if not cached and entries != 0:
        raise ValueError("uncached embedding takes no cache entries")
    rng, lookups = np.random.default_rng(12345), batch * bag
    tables = [rng.integers(-1000, 1001, (16 * table_pages, 64)).astype(np.float32)
              for _ in range(4)]
    shape = (lookups,) if batched else (batch, bag)
    segments = {"segment": rng.integers(0, lookups, (batch, bag))} if batched else {}
    caches = {"caches": [empty_cache(entries, 256) for _ in tables]} if cached else {}

    def call():
        rows = [np.where(rng.integers(0, 2, shape), 16 * rng.integers(0, table_pages // 2, shape),
                         rng.integers(0, 16 * table_pages, shape)) for _ in tables]
        return dict(tables=tables, indices=rows, **segments, **caches)

    return [call() for _ in range(concurrent_calls)]
