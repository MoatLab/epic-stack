// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_REPLAY_H
#define EPIC_REPLAY_H

#include "epic_types.h"

// ReplayHeader, ReplayFile records with SrEntryDesc extents, then ReplayWorker
// records with ops and SLM output padded to REPLAY_DATA_ALIGN bytes.
#define REPLAY_MAGIC 0x3230656361727431
#define REPLAY_BATCH_MAGIC 0x3330656361727431
#define REPLAY_DATA_ALIGN 8

typedef struct {
    uint64_t magic;
    uint64_t layout_bytes;
    uint32_t channels;
    uint32_t dies_per_channel;
} ReplayHeader;

typedef struct {
    ReplayHeader header;
    uint64_t repeats;
} ReplayBatch;

typedef struct {
    uint32_t param;
    uint32_t call;
    uint64_t file_size;
    uint64_t nr;
} ReplayFile;

static inline uint64_t replay_file_key(int call, int param) {
    return ((uint64_t)call << 32) | (uint32_t)param;
}

enum ReplayKind {
    REPLAY_SENSE,
    REPLAY_READ,
    REPLAY_WAIT_READ,
    REPLAY_DMA_ARGS,
    REPLAY_DMA_IN,
    REPLAY_DMA_OUT,
    REPLAY_WAIT_DMA,
    REPLAY_END,
    REPLAY_DIM_SIZE,
};

typedef struct ReplayOp {
    uint16_t kind;
    uint16_t word;
    uint32_t bytes;
    int32_t site;
    uint32_t compute_ns;
    int64_t offset;
} ReplayOp;

typedef struct ReplayWorker {
    int32_t call;
    int32_t node;
    int32_t number;
    epic_unit_id_t unit_id;
    int32_t kernel_index;
    int32_t worker;
    int32_t dump;
    int32_t num_ops;
    epic_bytes_t data_bytes;
} ReplayWorker;

static inline epic_bytes_t replay_data_span(epic_bytes_t data_bytes) {
    return (data_bytes + REPLAY_DATA_ALIGN - 1) / REPLAY_DATA_ALIGN * REPLAY_DATA_ALIGN;
}

#endif
