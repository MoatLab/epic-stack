// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_DEVICE_REPLAY_H
#define EPIC_DEVICE_REPLAY_H

#include "epic_replay.h"
#include "program.h"
#include "resources.h"

int64_t block_space_page(const Controller* n, epic_ppa_t phys);
const uint8_t* block_space_data(const ProgramInstance* pi, epic_ppa_t phys);
const CsdObj* replay_layout(const ProgramInstance* pi, int param);

void init_replay(Controller* n, const char* path);

typedef struct ReplayTimes {
    const EpicResource* engine;
    const EpicResource* local;
} ReplayTimes;

void add_replay_unit(Controller* n, epic_unit_id_t unit_id, int num_cores, ReplayTimes times);

void start_replay(Controller* n, const pthread_attr_t* attrs);

void queue_replay(KernelLaunch* launch);

int64_t replay_task_dma(Fiber* fiber, epic_unit_id_t unit_id, char* slm, epic_bytes_t bytes);

void write_replayed_outputs(KernelLaunch* launch);

#endif
