// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_DEVICE_CONTROLLER_H
#define EPIC_DEVICE_CONTROLLER_H

#include <glib.h>
#include <stdatomic.h>
#include <stdio.h>
#include <sys/queue.h>

#include "epic_cmdset.h"
#include "epic_device.h"

typedef struct RtContext RtContext;
typedef struct NvmeRequest NvmeRequest;

typedef struct {
    void* data;
    int fd;
    int64_t size;
} FlashImage;

typedef struct Controller {
    FlashImage flash;

    GHashTable* prog_set;
    uint16_t next_program;
    TAILQ_HEAD(, NvmeRequest) csd_cpl_queue;
    uint64_t next_key;
    struct GlobalObjTable* slm_table;
    struct GlobalObjTable* file_table;
    ProgCallStats call_stats;

    uint8_t num_rt;
    uint8_t rt_round_robin;
    struct Ring** poller_to_rt;
    struct Ring* rt_to_poller;
    int num_calls;
    atomic_int running_calls;

    struct ResourceTable* resources;
    enum { INTERLEAVE, BLOCK, ROTATE, SHUFFLE } grouping;
    int channels;
    int ftl_depth;
    int64_t ftl_ns;

    bool timed;
    FILE* timings;
    struct ssd* ssd;
    struct EpicBus* dram_bus;
    struct EpicBus* pcie_bus;
    struct Replay* replay;
    struct Ring* worker_queue;
    int num_replay;
} Controller;

char* load_resources(Controller* n, const char* path, bool timed);
void configure_device(Controller* n);
void start_device(Controller* n);
void submit_device(Controller* n, const void* command, void* tag);
EpicDeviceState poll_device(Controller* n, RtContext* ctx, EpicDeviceCompletion* completion);

#define EPIC_QUEUE_SIZE 65536

struct Ring* ring_create(size_t count);
bool ring_push(struct Ring* ring, void* obj);
void* ring_pop(struct Ring* ring);

#endif
