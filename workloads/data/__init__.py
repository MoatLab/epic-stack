# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

"""Representative calls shared by compiler experiments and workload checks."""

from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np

from epic import REPO_ROOT
from epic.interpretation.execute import run as interpret
from epic.errors import SimulationError
from workloads import database as db, embedding as emb, inference as ml, scan as scans
from . import database, embedding, inference, scan


@dataclass(frozen=True)
class Call:
    arguments: dict
    results: list
    objects: dict


@dataclass(frozen=True)
class Spec:
    function: object
    profile: Path
    calls: tuple
    inputs: object = None
    small: tuple = ()
    accelerator: str | None = None
    concurrent: bool = False
    # For these array results the final scalar result gives the valid prefix length.
    packed: tuple = ()

    def reference(self, args):
        program = self.function.program
        inputs = self.inputs(*args) if self.inputs else args
        calls, state = [], {}
        for values in [inputs] if isinstance(inputs, dict) else inputs:
            arguments = program.signature.bind((), values, error=SimulationError)
            current = {name: state.get(id(value), value) for name, value in arguments.items()} if state else arguments
            results, updates = interpret(program, current)
            state.update((id(arguments[name]), value) for name, value in updates.items())
            for i in self.packed:
                count = int(results[-1])
                if not 0 <= count <= len(results[i]):
                    raise ValueError(f"invalid packed result count {count} for {self.function.__name__}")
                results[i][count:] = np.ma.masked
            calls.append(Call(arguments, results, updates))
        return calls

    def runs(self, names=None):
        if names:
            return [(name, self.parse(name)) for name in names]
        return [(" ".join(map(str, args)) if self.inputs else str(i), args)
                for i, args in enumerate(self.calls)]

    def parse(self, text):
        if not self.inputs:
            return self.calls[int(text)]
        return tuple(int(x) if x.isdecimal() else x for x in text.split())


PROFILES_DIR = REPO_ROOT / "config/profiles"
EXTREME_CLS = PROFILES_DIR / "extreme_cls.json"
HYBRID_RECSYS = PROFILES_DIR / "hybrid_recsys.json"
MQA = PROFILES_DIR / "mqa.json"
VIDEO = PROFILES_DIR / "video.json"
QUERIES = PROFILES_DIR / "queries.json"
SCAN = PROFILES_DIR / "scan.json"
SELECT_JOIN = PROFILES_DIR / "select_join.json"
MAT = PROFILES_DIR / "select_join_mat.json"

SELECTION = ((100003, "mixed"),)
JOIN = ((100003, 10007, "mixed"),)
GATHER = ((100003, 20001),)

WORKLOADS = {spec.function: spec for spec in (
    Spec(scans.scan_knn, SCAN, ((256,),), scan.knn, (3,)),
    Spec(scans.scan_grep, SCAN, ((256,),), scan.grep, (3,)),
    Spec(scans.scan_bitmap, SCAN, ((1000,),), scan.value_runs, (2,)),
    Spec(scans.scan_stats32, SCAN, ((2001,), (262144, "mixed")),
         partial(scan.integers, dtype=np.uint32), (2001,), "nfp"),
    Spec(scans.scan_stats64, SCAN, ((131072,), (131072, "negative")),
         partial(scan.integers, dtype=np.uint64), (1001, "mixed"), "nfp"),
    Spec(ml.hybrid_recsys, HYBRID_RECSYS, ((512,), (4096,)), inference.hybrid_recsys, (257,), "nfp"),
    Spec(ml.video, VIDEO, ((1, "still"), (1, "motion")), inference.video, (1, "motion"), "npu"),
    Spec(ml.extreme_cls_topk, EXTREME_CLS, ((2, ml.TOP_K), (3, 10000)), inference.extreme_cls_topk,
         (2, ml.TOP_K), "npu"),
    Spec(ml.extreme_cls, EXTREME_CLS, ((2, 1000), (3, 20000)), inference.extreme_cls,
         (2, 1000), "npu"),
    Spec(ml.mqa, MQA, ((8, 64), (6, 1000), (1, 52500)), inference.mqa, (8, 64)),
    Spec(db.kv_get, QUERIES, ((3, 64, 64), (3, 200, 50), (2, 1000, 1000)), database.tree_get, (3, 16, 4)),
    Spec(db.kv_range, QUERIES, ((3, 64), (4, 1000)), database.tree_range, (2, 5)),
    Spec(emb.emb_lookup, QUERIES, ((3, 67, 33),), embedding.embedding, (1, 3, 8, 0, 8), concurrent=True),
    Spec(emb.emb_batch, QUERIES, ((3, 67, 33),),
         partial(embedding.embedding, batched=True), (1, 3, 8, 0, 8), "nfp", concurrent=True),
    Spec(emb.emb_cached, QUERIES, ((4, 64, 32, 64), (4, 64, 32, 100000)),
         partial(embedding.embedding, cached=True), (2, 3, 8, 16, 8), concurrent=True),
    Spec(emb.emb_cached_batch, QUERIES, ((2, 67, 32, 64), (4, 64, 32, 100000)),
         partial(embedding.embedding, cached=True, batched=True),
         (2, 3, 8, 16, 8)),
    Spec(db.sel_bitmap, SELECT_JOIN, SELECTION, database.selection, (1000, "mixed"), "nfp"),
    Spec(db.sel_pos, SELECT_JOIN, SELECTION, database.selection, (1000, "mixed"), "nfp"),
    Spec(db.sel_pos_keys, SELECT_JOIN, SELECTION, database.keyed_selection, (1000, "mixed")),
    Spec(db.mat_stream, MAT, SELECTION, database.masked_rows, (1000, "mixed"), "nfp"),
    Spec(db.join_bitmap, SELECT_JOIN, JOIN, partial(database.join, kind="bitmap"), (1001, 103, "mixed"),
         packed=(1,)),
    Spec(db.join_dense, SELECT_JOIN, JOIN, partial(database.join, kind="dense"), (1001, 103, "mixed")),
    Spec(db.join_pos, SELECT_JOIN, JOIN, partial(database.join, kind="positions"), (1001, 103, "mixed"),
         packed=(0, 1)),
    Spec(db.mat_build, MAT, ((100003, "mixed", 20001),), database.ranked_rows, (1000, "mixed", 100)),
    Spec(db.mat_gather, MAT, GATHER, database.gathered_rows, (1000, 100)),
    Spec(db.mat_gather_rows, MAT, GATHER, partial(database.gathered_rows, wide=True), (1000, 100)),
)}
