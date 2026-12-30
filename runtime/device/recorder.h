// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_DEVICE_RECORDER_H
#define EPIC_DEVICE_RECORDER_H

#include "program.h"
#include "epic_replay.h"

typedef struct {
    int num_calls;
    void (*launch)(const KernelLaunch* launch);
    void (*worker_op)(enum ReplayKind kind, const void* site, const void* from, const void* to,
                      int64_t bytes_or_token);
    void (*task_dma_out)(const Fiber* fiber, const char* slm, epic_bytes_t bytes);
    void (*file)(const ProgramInstance* pi, int param, const CsdObj* file);
} TraceRecorder;

G_GNUC_INTERNAL extern TraceRecorder* trace_recorder;

#endif
