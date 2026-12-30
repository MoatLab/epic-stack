# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

from __future__ import annotations

from epic.type_system import *
import epic

file_size = epic.dynamic_dim()
n_rows = epic.dynamic_dim()
n_pages = epic.dynamic_dim()


@epic.offload
def scan_stats64(file_data: u64[file_size].at(flash)) -> u64[3]:
    stats: u64[3]
    stats[0] = epic.max(file_data)
    stats[1] = epic.min(file_data)
    stats[2] = epic.sum(file_data)
    return stats


@epic.offload
def scan_stats32(file_data: u32[file_size].at(flash)) -> u32[3]:
    stats: u32[3]
    stats[0] = epic.max(file_data)
    stats[1] = epic.min(file_data)
    stats[2] = epic.sum(file_data)
    return stats


@epic.offload
def scan_knn(file_data: i64[n_rows, 256].at(flash)) -> i64[n_rows, 2]:
    query: i64[255]
    for j in epic.range(255):
        query[j] = j
    result: i64[n_rows, 2]
    for i in epic.range(n_rows):
        row = file_data[i]
        diff = query - row[1:]
        pair: i64[2]
        pair[0] = row[0]
        pair[1] = epic.sum(epic.where(diff > 0, diff, -diff))
        result[i] = pair
    return result


@epic.offload
def scan_grep(file_data: i8[n_pages, 4096].at(flash)) -> i64[n_pages]:
    result: i64[n_pages]
    for i in epic.range(n_pages):
        page = file_data[i]
        positions, count = epic.nonzero((page[:4095] == 67) & (page[1:] == 68))
        result[i] = positions[0].to(i64) if count > 0 else -1
    return result


@epic.offload
def scan_bitmap(file_data: i64[n_pages, 512].at(flash)) -> i64:
    prev_last: i64 = 0
    last: i64 = 0

    for i in epic.range(n_pages):
        page = file_data[i]
        last = prev_last if page[0] != prev_last else last
        change_positions, num_changes = epic.nonzero(page[1:] != page[:511])
        if num_changes > 0:
            last_change_pos = change_positions[num_changes - 1]
            last = page[last_change_pos]
        prev_last = page[511]

    return last
