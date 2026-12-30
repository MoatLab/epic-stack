// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_DEVICE_FILE_IO_H
#define EPIC_DEVICE_FILE_IO_H

#include <stdbool.h>
#include <stdint.h>
#include <sys/queue.h>

#include "epic_types.h"
#include "device_memory.h"

struct Controller;
struct Fiber;

typedef struct EpicFtlTask {
    void* buf;
    void* page;
    const CsdObj* file;
    uint64_t offset;
    uint64_t size;
    struct Fiber* issuer;
    int64_t number;
    epic_ns_t expire_time;
    TAILQ_ENTRY(EpicFtlTask) entry;
} EpicFtlTask;

typedef TAILQ_HEAD(FtlTaskList, EpicFtlTask) FtlTaskList;

void epic_read(struct Controller* n, const EpicFtlTask* task);

int set_file_offset(uint64_t capacity, CsdObj* file_obj);

uint64_t file_run(const CsdObj* file, uint64_t offset, uint64_t size, uint64_t* run, uint32_t* extent);

#endif
