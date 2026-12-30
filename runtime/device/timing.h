// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_DEVICE_TIMING_H
#define EPIC_DEVICE_TIMING_H

#include <stdint.h>
#include <time.h>

#include "scheduler.h"

#define EPIC_BUS_BUCKET_NS 4096

typedef struct EpicBus EpicBus;
EpicBus* epic_bus_new(double bytes_per_ns);
epic_ns_t epic_bus_transfer(EpicBus* bus, epic_ns_t now_ns, epic_ns_t sched_time_ns, uint64_t xfer_bytes);

static inline epic_ns_t monotonic_ns(void) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return now.tv_sec * 1000000000LL + now.tv_nsec;
}

epic_ns_t mark_free(RtContext* rt_ctx);

void spin_until(epic_ns_t time_ns);

void count_deadline(DeadlineStats* stats, epic_ns_t late_ns);

void add_deadlines(ProgramInstance* pi, const DeadlineStats* stats);

void record_deadline(const RtContext* rt_ctx, ProgramInstance* pi, epic_ns_t due_ns);

epic_ns_t time_flash_read(Controller* n, epic_ns_t now_ns, epic_ns_t issue_ns, uint64_t offset, uint64_t bytes);

epic_ns_t time_worker_read(Controller* n, epic_ns_t now_ns, uint64_t lpn, uint64_t bytes);

epic_ns_t time_slm_dma(Controller* n, epic_ns_t now, epic_ns_t start, epic_bytes_t bytes);

void timed_exec(intptr_t instance);

void split_cores(const Controller* n, pthread_attr_t* arm, pthread_attr_t* replay);
void start_timed_thread(const pthread_attr_t* attrs, const char* name, void* (*run)(void*), void* arg);

void report_timed_call(const ProgramInstance* pi);

#endif
