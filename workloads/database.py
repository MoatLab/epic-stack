# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

from __future__ import annotations

from epic.type_system import *
import epic

n_nodes = epic.dynamic_dim()
batch = epic.dynamic_dim()
n_values = epic.dynamic_dim()
range_size = epic.dynamic_dim()


@epic.extern(devices=["nfp", "arm"])
def btree_child(node: i64[512], key: i64) -> i64:
    ...


@epic.extern(devices=["nfp", "arm"])
def btree_value(node: i64[512], key: i64) -> i64[8]:
    ...


# roots[i] is the node keys[i] starts at; `levels` counts from it down to the leaf.
@epic.offload(sources=[epic.WORKLOAD_LIB_DIR / "btree.c"])
def kv_get(db: i64[n_nodes, 512].at(flash), keys: i64[batch].at(host),
           roots: i64[batch].at(host), levels: i32) -> i64[batch, 8]:
    node: i64[batch]
    for i in epic.range(batch):
        node[i] = roots[i]
    for _ in epic.range(levels - 1):
        for i in epic.range(batch):
            node[i] = btree_child(db[node[i]], keys[i])
    values: i64[batch, 8]
    for i in epic.range(batch):
        values[i] = btree_value(db[node[i]], keys[i])
    return values


# An entry of the lowest index level holds an exclusive key bound and the row of
# `values` its key is stored in; the rows are in key order.
@epic.offload(sources=[epic.WORKLOAD_LIB_DIR / "btree.c"])
def kv_range(index: i64[n_nodes, 512].at(flash), values: i64[n_values, 8].at(flash),
             begin: i64, root: i64, levels: i32) -> (i64, i64[range_size, 8]):
    node: i64 = root
    for _ in epic.range(levels):
        node = btree_child(index[node], begin)
    range_rows = values[node:node + range_size]
    return epic.sum(range_rows[:, 0]), range_rows


t_rows = epic.dynamic_dim()
d_rows = epic.dynamic_dim()
probe_rows = epic.dynamic_dim()
build_rows = epic.dynamic_dim()
out_rows = epic.dynamic_dim()


@epic.offload
def sel_bitmap(col: i32[t_rows].at(flash), threshold: i32) -> (bool[t_rows], i32):
    mask = col > threshold
    num_selected = epic.sum(mask.to(i32))
    return mask.ref, num_selected


@epic.extern(devices=["arm"], ops_per_call="build_rows * 5")
def hash_build_masked(keys: i64[build_rows], mask: bool[build_rows]) -> (i64[build_rows, 4], i32):
    ...


@epic.extern(devices=["arm"], ops_per_call="probe_rows * 6")
def hash_probe_masked(table: i64[build_rows, 4], keys: i64[probe_rows],
                      mask: bool[probe_rows]) -> (bool[probe_rows], i32[probe_rows], i32):
    ...


@epic.offload(sources=[epic.WORKLOAD_LIB_DIR / "epic_hash_join.c"])
def join_bitmap(
    probe_key: i64[t_rows].at(flash), probe_mask: bool[t_rows].at(slm), build_key: i64[d_rows].at(flash),
    build_mask: bool[d_rows].at(slm)) -> (bool[t_rows], i32[t_rows], i32):
    table, num_inserted = hash_build_masked(build_key, build_mask)
    out_mask, out_build, num_matches = hash_probe_masked(table, probe_key, probe_mask)
    return out_mask.ref, out_build.ref, num_matches


@epic.offload
def mat_stream(payload: i64[t_rows].at(flash), mask: bool[t_rows].at(slm)) -> i64[t_rows]:
    return epic.compact(epic.where(mask, payload, 0), mask)


@epic.offload
def mat_gather_rows(payload: i8[t_rows, 64].at(flash),
                    pos: i32[out_rows].at(slm)) -> i8[out_rows, 64]:
    return payload[pos]


@epic.offload
def sel_pos(col: i32[t_rows].at(flash), threshold: i32) -> (i32[t_rows], i32):
    pos, n = epic.nonzero(col > threshold)
    return pos.ref, n


@epic.offload
def sel_pos_keys(col: i32[t_rows].at(flash), key: i64[t_rows].at(flash),
                 threshold: i32) -> (i64[t_rows], i32[t_rows], i32):
    mask = col > threshold
    keys, pos, n = epic.compact(epic.where(mask, key, 0), mask)
    return keys.ref, pos.ref, n


@epic.extern(devices=["arm"], ops_per_call="build_rows * 8")
def hash_build(keys: i64[build_rows]) -> i64[build_rows, 4]:
    ...


@epic.extern(devices=["arm"], ops_per_call="probe_rows * 12")
def hash_probe(table: i64[build_rows, 4], keys: i64[probe_rows],
               pos: i32[probe_rows]) -> (i32[probe_rows], i32[probe_rows], i32):
    ...


@epic.offload(sources=[epic.WORKLOAD_LIB_DIR / "epic_hash_join.c"])
def join_pos(probe_keys: i64[probe_rows].at(slm), probe_pos: i32[probe_rows].at(slm),
             build_keys: i64[build_rows].at(slm)) -> (i32[probe_rows], i32[probe_rows], i32):
    table = hash_build(build_keys)
    out_pos, out_build_row, num_matches = hash_probe(table, probe_keys, probe_pos)
    return out_pos.ref, out_build_row.ref, num_matches


@epic.offload
def join_dense(probe_key: i64[t_rows].at(flash), probe_mask: bool[t_rows].at(slm),
               build_mask: bool[d_rows].at(slm)) -> (bool[t_rows], i32):
    in_range = (probe_key >= 0) & (probe_key < build_mask.shape[0].to(i64))
    out_mask = probe_mask & in_range & build_mask[probe_key if in_range else 0]
    m = epic.sum(out_mask.to(i32))
    return out_mask.ref, m


@epic.offload
def mat_gather(payload: i64[t_rows].at(flash), pos: i32[out_rows].at(slm)) -> i64[out_rows]:
    return payload[pos]


@epic.offload
def mat_build(payload: i64[d_rows].at(flash), build_mask: bool[d_rows].at(slm),
              build_row: i32[out_rows].at(slm)) -> i64[out_rows]:
    values, pos, n = epic.compact(epic.where(build_mask, payload, 0), build_mask)
    return values[build_row]
