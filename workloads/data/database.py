# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

import numpy as np


def _value_words(keys):
    return keys[..., None] * 16 + 1 + np.arange(8)


def _tree(trees, levels, fanout, inner_bound):
    sizes = [trees * fanout**level for level in range(levels)]
    level_nodes = np.split(np.random.default_rng(12345).permutation(sum(sizes)), np.cumsum(sizes)[:-1])
    nodes = np.zeros((sum(sizes), 512), np.int64)
    for level, (parents, children) in enumerate(zip(level_nodes, level_nodes[1:]), 1):
        _write_entries(nodes, parents, inner_bound(level, np.arange(len(children))), children)
    return nodes, level_nodes


def _write_entries(nodes, node_ids, bounds, targets):
    fanout = len(targets) // len(node_ids)
    nodes[node_ids, 0] = fanout
    nodes[node_ids, 1:2 * fanout:2] = bounds.reshape(-1, fanout)
    nodes[node_ids, 2:2 * fanout + 1:2] = targets.reshape(-1, fanout)


def tree_get(levels, batch, trees):
    nodes, level_nodes = _tree(trees, levels, 8,
                      lambda level, child: (child + 1) * 40 * 8**(levels - 1 - level))
    stored = np.arange(40 * len(level_nodes[-1]))
    nodes[level_nodes[-1], 0] = 40
    nodes[level_nodes[-1], 1:361] = np.c_[stored, _value_words(stored)].reshape(-1, 360)
    i, tree_keys = np.arange(batch), len(stored) // trees
    keys = np.where(i % 7 == 6, len(stored) + i, i % trees * tree_keys + (i * 997 + 13) % tree_keys)
    return {"db": nodes, "keys": keys, "roots": level_nodes[0][i % trees], "levels": levels}


def tree_range(levels, size):
    def bound(row):
        return 3 * row + 8

    num_trees = 4
    nodes, level_nodes = _tree(num_trees, levels, 12,
                               lambda level, child: bound((child + 1) * 12**(levels - level)))
    rows = np.arange(12 * len(level_nodes[-1]))
    _write_entries(nodes, level_nodes[-1], bound(rows + 1), rows)
    keys, last = 3 * rows + 10, len(rows) - size
    values = _value_words(keys)
    calls = []
    for row, begin in ((0, 0), (last // 2, keys[last // 2]),
                       (2 * last // 3, keys[2 * last // 3] - 1), (last, keys[last])):
        calls.append({"index": nodes, "values": values, "begin": begin, "levels": levels,
                      "root": level_nodes[0][row * num_trees // len(rows)], "range_size": size})
    return calls


def selection(rows, pattern):
    rng, row = np.random.default_rng(12345), np.arange(rows)
    col = np.choose(row // 1024 % 3, [
        rng.integers(499, 503, rows), -rng.integers(0, 500, rows),
        np.where(rng.integers(0, 5, rows) == 0, 2**31 - 1, 501)])
    return {"col": col.astype(np.int32), "threshold": {"none": 2**31 - 1, "all": -2**31, "mixed": 500}[pattern]}


def keyed_selection(rows, selected):
    return selection(rows, selected) | {"key": _sparse_words(rows)}


def _sparse_words(rows, *width):
    words = np.random.default_rng(12345).integers(-2**63, 2**63, (rows, *width))
    words[::5] = 0
    return words


def _selected(rows, selected, page_rows=512):
    if selected != "mixed":
        return np.full(rows, {"none": False, "all": True}[selected])
    page = np.arange(rows) // page_rows % 3
    return (page == 2) | ((page == 0) & (np.random.default_rng(12345).integers(0, 4, rows) == 0))


def _positions(count, taken, order="drawn"):
    if order == "ordered":
        return (np.arange(taken) * count // taken).astype(np.int32)
    return np.random.default_rng(12345).integers(0, count, taken).astype(np.int32)


def masked_rows(rows, selected):
    return {"payload": _sparse_words(rows), "mask": _selected(rows, selected)}


def ranked_rows(rows, selected, taken):
    mask = _selected(rows, selected)
    return {"payload": _sparse_words(rows), "build_mask": mask, "build_row": _positions(mask.sum(), taken)}


def gathered_rows(rows, taken, order="drawn", wide=False):
    return {"payload": _sparse_words(rows, 8).view(np.int8) if wide else _sparse_words(rows),
            "pos": _positions(rows, taken, order)}


def join(probe_rows, build_rows, selected, *, kind):
    rng, row = np.random.default_rng(12345), np.arange(probe_rows)
    build = np.arange(build_rows)
    build_keys = build if kind == "dense" else 3 * (build - (build % 3 == 2))
    if build_rows:
        matching = build_keys[rng.integers(0, build_rows, probe_rows)]
    else:
        matching = np.full(probe_rows, 5)
    if selected == "all" and build_rows:
        probe_keys = matching
    else:
        probe_keys = np.choose(np.maximum(row % 8, 4 if build_rows else 5) - 4,
                               [matching, -1 - row, (row + 1) << 32, np.full(probe_rows, 3 * build_rows)])

    if kind == "positions":
        return dict(probe_keys=probe_keys, probe_pos=(2 * row + 7).astype(np.int32), build_keys=build_keys)

    def mask(rows, empty):
        if selected == "all":
            return np.ones(rows, bool)
        return (rng.integers(0, 2, rows) == 1) & (selected != empty)

    args = dict(probe_key=probe_keys, probe_mask=mask(probe_rows, "no-probe"),
                build_mask=mask(build_rows, "no-build"))
    if kind == "bitmap":
        args["build_key"] = build_keys
    return args
