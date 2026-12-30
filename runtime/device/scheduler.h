// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_DEVICE_SCHEDULER_H
#define EPIC_DEVICE_SCHEDULER_H

#include <setjmp.h>
#include <stdbool.h>
#include <stdint.h>
#include <sys/queue.h>

#include "program.h"

typedef struct StackSlot {
    aco_share_stack_t* stack;
    TAILQ_ENTRY(StackSlot) entry;
} StackSlot;

struct RtContext {
    Controller* n;
    int id;
    aco_t* rt_co;
    TAILQ_HEAD(, StackSlot) stack_list;
    TAILQ_HEAD(, Fiber) fibers;
    bool seeded;
    uint64_t choices;
    FtlTaskList idle_tasks;
    Ends worker_reads, worker_dmas;
    jmp_buf* worker_exit;
    epic_ns_t free_since;
};

void init_rt_rings(Controller* n);

RtContext* init_runtime_context(Controller* n, int rt_id, const uint64_t* seed);

void init_rt_threads(Controller* n);

bool rt_step(RtContext* rt_ctx);

void start_fiber(RtContext* rt_ctx, ProgramInstance* pi, Fiber* fiber, EpicNodeFunc fn, int node);

void run_worker(RtContext* rt_ctx, EpicKernelFunc entry, ProgramInstance* pi, intptr_t worker, void* args);

void queue_launch(KernelLaunch* launch);

void yield_once(void);

void suspend_for(Wait wait, bool already_free);

static inline Fiber* this_fiber(void) { return aco_get_arg(); }

RtContext* this_context(void);

#endif
