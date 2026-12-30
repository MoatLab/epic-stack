// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_DEVICE_PROGRAM_H
#define EPIC_DEVICE_PROGRAM_H

#include <glib.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>

#include "resources.h"
#include "epic_rt.h"
#include "controller.h"
#include "file_io.h"
#include "libaco/aco.h"
#include "device_memory.h"

struct StackSlot;

typedef struct ActiveProgram {
    int ref_count;
    int file_fd;
    char* image;
    uint32_t size, loaded;
    void* dl_handle;
    const EpicProgramDesc* desc;
} ActiveProgram;

typedef struct KernelLaunch {
    intptr_t handle;
    struct ProgramInstance* pi;
    int node;
    int number;
    epic_unit_id_t unit_id;
    int kernel_index;
    EpicKernelFunc entry;
    void* args;
    epic_bytes_t args_bytes;
    int workers;
    atomic_bool done;
    const struct ReplayLaunch* trace;
    epic_ns_t start_time;
    _Atomic epic_ns_t end_time;
    atomic_int next_worker;
    atomic_int workers_left;
    TAILQ_ENTRY(KernelLaunch) entry_in_queue;
} KernelLaunch;

#define MAX_PENDING 256

typedef struct Ends {
    epic_ns_t ends[MAX_PENDING];
    int64_t num;
} Ends;

static inline int64_t add_end(Ends* ends, epic_ns_t end) {
    ends->ends[ends->num++ % MAX_PENDING] = end;
    return ends->num;
}

epic_ns_t issue_end(const Ends* ends, int64_t token);

static inline epic_ns_t end_before_last(const Ends* ends, int64_t offset) {
    return (uint64_t)offset < (uint64_t)ends->num ? ends->ends[(ends->num - 1 - offset) % MAX_PENDING] : 0;
}

static inline epic_ns_t issue_time(const Ends* ends, int depth, epic_ns_t time) {
    return epic_max_time(time, end_before_last(ends, depth - 1));
}

typedef enum { WAIT_NONE, WAIT_NODE, WAIT_MUTEX, WAIT_OBJECT, WAIT_LAUNCH, WAIT_TIME } WaitKind;

typedef struct Wait {
    WaitKind kind;
    union {
        int node;
        CsdObj* object;
        KernelLaunch* launch;
        epic_ns_t time;
    };
} Wait;

typedef struct Fiber {
    struct ProgramInstance* pi;
    EpicNodeFunc fn;
    int node;
    bool done;
    int launches;
    Wait wait;
    Ends dmas;
    Ends ftl_reads;
    const char* outputs;
    const char* outputs_end;
    struct StackSlot* stack;
    aco_t* co;
    TAILQ_ENTRY(Fiber) entry;
} Fiber;

typedef struct DeadlineStats {
    int64_t deadlines;
    int64_t missed;
    epic_ns_t missed_ns;
    epic_ns_t missed_max_ns;
} DeadlineStats;

typedef struct Binding {
    CsdObj* object;
    const CsdObj* layout;
} Binding;

typedef struct ProgramInstance {
    Controller* n;
    int number;
    ActiveProgram* program;
    const EpicProgramDesc* desc;
    NvmeRequest* exec_req;

    uint64_t* params;
    Binding* globals;

    uint64_t* data;
    int8_t* frame;

    int status;
    atomic_bool ended;

    Fiber exec;
    Fiber* nodes;

    pthread_spinlock_t lock;
    GHashTable* blocks;
    FtlTaskList reads;
    KernelLaunch* launches;
    TAILQ_HEAD(, KernelLaunch) launch_queue, free_launches;

    ProgCallStats stats;

    epic_ns_t start_time;
    epic_ns_t end_time;
    int end_cpu;
    DeadlineStats deadlines;
} ProgramInstance;

#endif
