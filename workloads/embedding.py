# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

from __future__ import annotations

from epic.type_system import *
import epic

batch = epic.dynamic_dim()
n_rows = epic.dynamic_dim()
bag = epic.dynamic_dim()
cache_bytes = epic.dynamic_dim()
lookups = epic.dynamic_dim()


@epic.offload
def emb_lookup(tables: List[f32[n_rows, 64].at(flash), 4],
               indices: List[i64[batch, bag].at(host), 4]) -> List[f32[batch, 64], 4]:
    outputs = []
    for table, idx in zip(tables, indices):
        pooled: f32[batch, 64]
        for sample in epic.range(batch):
            pooled[sample] = table[idx[sample]].sum(axis=0)
        outputs.append(pooled)
    return tuple(outputs)


@epic.extern(devices=["arm"], ops_per_call="lookups * 64")
def row_cache_lookup(cache: i8[cache_bytes].at(slm).mut(), keys: i64[lookups],
                     num_keys: i32) -> (f32[lookups, 64], i64[lookups], i32[lookups], i32):
    ...


@epic.extern(devices=["arm"], ops_per_call="lookups * 64")
def row_cache_fill(cache: i8[cache_bytes].at(slm).mut(), miss_keys: i64[lookups], miss_pos: i32[lookups],
                   rows: f32[lookups, 64], num_misses: i32, out: f32[lookups, 64].at(slm).mut()) -> None:
    ...


@epic.inline
def _cached_rows(cache, table, keys, count):
    rows, miss_keys, miss_pos, misses = row_cache_lookup(cache, keys, count)
    row_cache_fill(cache, miss_keys, miss_pos, table[miss_keys[:misses]], misses, rows)
    return rows


@epic.offload(sources=[epic.WORKLOAD_LIB_DIR / "epic_cache.c"])
def emb_cached(
    caches: List[i8[cache_bytes].at(slm).mut(), 4], tables: List[f32[n_rows, 64].at(flash), 4],
    indices: List[i64[batch, bag].at(host), 4]) -> List[f32[batch, 64], 4]:
    outputs = []
    for cache, table, idx in zip(caches, tables, indices):
        pooled: f32[batch, 64]
        for sample in epic.range(batch):
            rows = _cached_rows(cache, table, idx[sample], bag)
            pooled[sample] = rows.sum(axis=0)
        outputs.append(pooled)
    return tuple(outputs)


@epic.inline
def _pool_segments(rows, segment):
    pooled: f32[batch, 64]
    for sample in epic.range(batch):
        pooled[sample] = rows[segment[sample]].sum(axis=0)
    return pooled


@epic.offload
def emb_batch(
    tables: List[f32[n_rows, 64].at(flash), 4], indices: List[i64[lookups].at(host), 4],
    segment: i64[batch, bag].at(host)) -> List[f32[batch, 64], 4]:
    outputs = []
    for table, idx in zip(tables, indices):
        rows = table[idx]
        pooled = _pool_segments(rows, segment)
        outputs.append(pooled)
    return tuple(outputs)


@epic.offload(sources=[epic.WORKLOAD_LIB_DIR / "epic_cache.c"])
def emb_cached_batch(
    caches: List[i8[cache_bytes].at(slm).mut(), 4], tables: List[f32[n_rows, 64].at(flash), 4],
    indices: List[i64[lookups].at(host), 4], segment: i64[batch, bag].at(host)) -> List[f32[batch, 64], 4]:
    outputs = []
    for cache, table, idx in zip(caches, tables, indices):
        rows = _cached_rows(cache, table, idx, lookups)
        pooled = _pool_segments(rows, segment)
        outputs.append(pooled)
    return tuple(outputs)
