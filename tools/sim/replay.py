# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

import dataclasses
import functools
import itertools

import numpy as np

from epic._abi import (REPLAY_BATCH_MAGIC, ReplayBatch,
                       REPLAY_DATA_ALIGN as DATA_ALIGN, REPLAY_END as END, REPLAY_MAGIC as MAGIC,
                       ReplayFile as FILE, ReplayHeader as HEADER, ReplayOp as OP, ReplayWorker as WORKER,
                       SrEntryDesc as EXTENT)
from epic.errors import EpicError


@dataclasses.dataclass
class Worker:
    header: np.void
    ops: np.ndarray

    @functools.cached_property
    def steps(self):
        kernel_index = int(self.header["kernel_index"])
        sites = itertools.chain([0], self.ops["site"].tolist())
        return [(kernel_index, site, prev) for prev, site in itertools.pairwise(sites)]


def read_workers(recording):
    workers, offset = [], 0
    while offset < len(recording):
        header = np.frombuffer(recording, WORKER, 1, offset)[0]
        count = int(header["num_ops"])
        if count <= 0:
            raise EpicError("empty worker recording")
        ops = np.frombuffer(recording, OP, count, offset + WORKER.itemsize)
        if ops["kind"][-1] != END:
            raise EpicError("missing end of worker recording")
        workers.append(Worker(header, ops))
        size = int(header["data_bytes"])
        if size < 0:
            raise EpicError("negative worker data size")
        data_span = -(-size // DATA_ALIGN) * DATA_ALIGN
        offset += WORKER.itemsize + ops.nbytes + data_span
    if offset != len(recording):
        raise EpicError("incomplete worker recording")
    return workers


def header(geometry, layout_bytes):
    return np.array((MAGIC, layout_bytes, *geometry), dtype=HEADER).tobytes()


@dataclasses.dataclass
class Trace:
    repeats: int
    layout: memoryview
    recording: memoryview
    files: list
    workers: list


def read_trace(data, geometry):
    data = memoryview(data)
    h = np.frombuffer(data, HEADER, 1)[0]
    prefix, repeats = HEADER.itemsize, 1
    if h["magic"] == REPLAY_BATCH_MAGIC:
        prefix = ReplayBatch.itemsize
        repeats = int(np.frombuffer(data, ReplayBatch, 1)[0]["repeats"])
    elif h["magic"] != MAGIC:
        raise EpicError("unexpected trace format")
    if (h["channels"], h["dies_per_channel"]) != geometry:
        raise EpicError("unexpected NAND geometry")
    end = prefix + int(h["layout_bytes"])
    if end > len(data):
        raise EpicError("incomplete replay layout")
    layout, recording = data[prefix:end], data[end:]
    files, pos = [], 0
    while pos < len(layout):
        file = np.frombuffer(layout, FILE, 1, pos)[0]
        if not file["nr"]:
            raise EpicError("missing replay file extents")
        files.append(file)
        pos += FILE.itemsize + int(file["nr"]) * EXTENT.itemsize
    if pos != len(layout):
        raise EpicError("invalid replay layout length")
    return Trace(repeats, layout, recording, files, read_workers(recording))


def combine(path, inputs, repeats, geometry):
    traces = [read_trace(bytearray(data), geometry) for data in inputs]
    if not traces or repeats < 1 or repeats * len(traces) > np.iinfo(np.int32).max:
        raise EpicError("invalid replay repeat count")
    for call, trace in enumerate(traces):
        if trace.repeats != 1 or not trace.workers:
            raise EpicError("expected a single recorded call")
        for record in itertools.chain(trace.files, (w.header for w in trace.workers)):
            if record["call"]:
                raise EpicError("expected a single recorded call")
            record["call"] = call

    header = (REPLAY_BATCH_MAGIC, sum(len(t.layout) for t in traces), *geometry)
    with path.open("wb") as stream:
        stream.write(np.array((header, repeats), dtype=ReplayBatch))
        stream.writelines(t.layout for t in traces)
        stream.writelines(t.recording for t in traces)
