// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#define _GNU_SOURCE
#include <stdio.h>
#include <json-c/json.h>
#include <stdlib.h>

#include "bbssd/ftl.h"
#include "timing.h"
#include "epic_die.h"
#include "controller.h"

#define MISSED_NS 1000

void spin_until(epic_ns_t time_ns) {
    while (monotonic_ns() < time_ns) {
        __builtin_ia32_pause();
    }
}

epic_ns_t mark_free(RtContext* rt_ctx) {
    rt_ctx->free_since = monotonic_ns();
    return rt_ctx->free_since;
}

void count_deadline(DeadlineStats* stats, epic_ns_t late) {
    stats->deadlines++;
    if (late > MISSED_NS) {
        stats->missed++;
        stats->missed_ns += late;
        stats->missed_max_ns = MAX(stats->missed_max_ns, late);
    }
}

void add_deadlines(ProgramInstance* pi, const DeadlineStats* stats) {
    pthread_spin_lock(&pi->lock);
    pi->deadlines.deadlines += stats->deadlines;
    pi->deadlines.missed += stats->missed;
    pi->deadlines.missed_ns += stats->missed_ns;
    pi->deadlines.missed_max_ns = MAX(pi->deadlines.missed_max_ns, stats->missed_max_ns);
    pthread_spin_unlock(&pi->lock);
}

void record_deadline(const RtContext* rt_ctx, ProgramInstance* pi, epic_ns_t due_ns) {
    epic_ns_t now = monotonic_ns();
    DeadlineStats start = { 0 };
    count_deadline(&start, now - MAX(due_ns, rt_ctx->free_since));
    add_deadlines(pi, &start);
}

#define EPIC_BUS_BUCKETS (1 << 18)
#define EPIC_BUS_COUNT_BITS 20
#define UNQUEUED_DMA_BYTES 64

struct EpicBus {
    double bytes_per_ns;
    uint32_t bucket_bytes;
    _Alignas(64) _Atomic uint64_t full;
    _Alignas(64) _Atomic uint64_t buckets[EPIC_BUS_BUCKETS];
};

EpicBus* epic_bus_new(double bytes_per_ns) {
    EpicBus* bus = aligned_alloc(64, sizeof(EpicBus));
    if (!bus)
        epic_die("cannot hold a bus model of %zu bytes", sizeof(EpicBus));
    bus->bytes_per_ns = bytes_per_ns;
    bus->bucket_bytes = MAX(bytes_per_ns * EPIC_BUS_BUCKET_NS, 1);
    atomic_init(&bus->full, 0);
    for (int i = 0; i < EPIC_BUS_BUCKETS; i++) {
        atomic_init(&bus->buckets[i], 0);
    }
    return bus;
}

static uint32_t reserve(EpicBus* bus, uint64_t b, uint64_t bytes, uint32_t* before) {
    _Atomic uint64_t* bucket = &bus->buckets[b % EPIC_BUS_BUCKETS];
    uint64_t empty = b << 32;
    uint64_t held = atomic_load_explicit(bucket, memory_order_relaxed);
    bool stale = held >> 32 != empty >> 32;
    if (stale && atomic_compare_exchange_strong(bucket, &held, empty))
        held = empty;
    if ((uint32_t)held >= bus->bucket_bytes)
        return 0;
    uint32_t wanted = MIN(bytes, bus->bucket_bytes);
    *before = (uint32_t)atomic_fetch_add(bucket, wanted);
    return *before >= bus->bucket_bytes ? 0 : MIN(wanted, bus->bucket_bytes - *before);
}

static uint64_t run_start(uint64_t full) { return full >> EPIC_BUS_COUNT_BITS; }

static uint64_t run_end(uint64_t full) { return run_start(full) + full % (1 << EPIC_BUS_COUNT_BITS); }

static void add_full(EpicBus* bus, uint64_t full, uint64_t first, uint64_t end) {
    uint64_t start = run_start(full);
    uint64_t full_end = run_end(full);
    if (end <= full_end || first < start)
        return;
    if (first > full_end)
        start = first;
    start = MAX(start, end - MIN(end, EPIC_BUS_BUCKETS));
    atomic_compare_exchange_strong(&bus->full, &full, start << EPIC_BUS_COUNT_BITS | (end - start));
}

epic_ns_t epic_bus_transfer(EpicBus* bus, epic_ns_t now_ns, epic_ns_t sched_time_ns, uint64_t xfer_bytes) {
    epic_ns_t unqueued = sched_time_ns + (int64_t)(xfer_bytes / bus->bytes_per_ns);
    if (!xfer_bytes)
        return unqueued;
    uint64_t present = now_ns / EPIC_BUS_BUCKET_NS;
    uint64_t full = atomic_load_explicit(&bus->full, memory_order_relaxed);
    uint64_t first = sched_time_ns / EPIC_BUS_BUCKET_NS;
    uint64_t run_end_bucket = run_end(full);
    if (first >= run_start(full) && first < run_end_bucket)
        first = run_end_bucket;
    uint64_t b = first;
    uint32_t before = 0, taken;
    while (true) {
        if (b >= present + EPIC_BUS_BUCKETS)
            epic_die("a bus is reserved more than %ld ms ahead, the length of its table",
                     (long)EPIC_BUS_BUCKETS * EPIC_BUS_BUCKET_NS / 1000000);
        taken = reserve(bus, b, xfer_bytes, &before);
        xfer_bytes -= taken;
        if (!xfer_bytes)
            break;
        b++;
    }
    if (b > first)
        add_full(bus, full, first, b);
    epic_ns_t end = b * EPIC_BUS_BUCKET_NS + (int64_t)((before + taken) / bus->bytes_per_ns);
    return MAX(end, unqueued);
}

epic_ns_t time_slm_dma(Controller* n, epic_ns_t now, epic_ns_t start, epic_bytes_t bytes) {
    if (bytes <= UNQUEUED_DMA_BYTES)
        return start + (epic_ns_t)(bytes / n->dram_bus->bytes_per_ns);
    return epic_bus_transfer(n->dram_bus, MIN(now, start), start, bytes);
}

static epic_ns_t time_slm_end(Controller* n, epic_ns_t now_ns, FlashTransfer flash, uint64_t bytes) {
    epic_ns_t dram_end = epic_bus_transfer(n->dram_bus, now_ns, flash.start, bytes);
    return MAX(flash.end, dram_end);
}

epic_ns_t time_flash_read(Controller* n, epic_ns_t now_ns, epic_ns_t issue_ns, uint64_t offset,
                        uint64_t bytes) {
    epic_ns_t issued = issue_ns + n->ftl_ns;
    if (!bytes)
        return issued;
    FlashTransfer flash = ssd_read_seq(n->ssd, offset, bytes, issued);
    return time_slm_end(n, now_ns, flash, bytes);
}

epic_ns_t time_worker_read(Controller* n, epic_ns_t now_ns, uint64_t lpn, uint64_t bytes) {
    FlashTransfer flash = ssd_transfer(n->ssd, get_maptbl_ent(n->ssd, lpn), bytes, now_ns);
    return time_slm_end(n, now_ns, flash, bytes);
}

static void transfer_host_objects(ProgramInstance* pi, bool results) {
    Controller* n = pi->n;
    for (int i = 0; i < pi->desc->num_params; i++) {
        EpicParamDesc param = pi->desc->params[i];
        if (!param.temporary || param.result != results)
            continue;
        uint64_t bytes = pi->globals[i].object->buf_num_bytes;
        pi->stats.host_transfers++;
        pi->stats.host_transfer_bytes += bytes;
        epic_ns_t now = mark_free(this_context());
        epic_ns_t pcie_end = epic_bus_transfer(n->pcie_bus, now, now, bytes);
        epic_ns_t dram_end = epic_bus_transfer(n->dram_bus, now, now, bytes);
        suspend_for((Wait) { WAIT_TIME, .time = MAX(pcie_end, dram_end) }, true);
    }
}

void timed_exec(intptr_t instance) {
    ProgramInstance* pi = (ProgramInstance*)instance;
    transfer_host_objects(pi, false);
    pi->desc->exec(instance);
    transfer_host_objects(pi, true);
}

static int host_value(int cpu, const char* name, int missing) {
    char path[80];
    int value;
    snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/%s", cpu, name);
    FILE* file = fopen(path, "r");
    if (!file)
        return missing;
    if (fscanf(file, "%d", &value) != 1)
        value = missing;
    fclose(file);
    return value;
}

static int count_replay_cores(const Controller* n, int cores) {
    int threads = n->num_replay + n->num_rt;
    return cores >= threads ? n->num_replay + (cores - threads) / 2 : MAX(cores * n->num_replay / threads, 1);
}

void split_cores(const Controller* n, pthread_attr_t* arm, pthread_attr_t* replay) {
    cpu_set_t allowed, cores;
    int core_of[CPU_SETSIZE];
    if (sched_getaffinity(0, sizeof(allowed), &allowed))
        epic_die("cannot read the host cores this process may use");
    CPU_ZERO(&cores);
    for (int cpu = 0; cpu < CPU_SETSIZE; cpu++) {
        if (CPU_ISSET(cpu, &allowed)) {
            core_of[cpu] = host_value(cpu, "topology/thread_siblings_list", cpu);
            CPU_SET(core_of[cpu], &cores);
        }
    }
    if (CPU_COUNT(&cores) <= 1)
        return;
    int left = count_replay_cores(n, CPU_COUNT(&cores));
    for (int core = 0; core < CPU_SETSIZE; core++) {
        if (CPU_ISSET(core, &cores) && left-- <= 0)
            CPU_CLR(core, &cores);
    }
    cpu_set_t replay_cpus;
    CPU_ZERO(&replay_cpus);
    for (int cpu = 0; cpu < CPU_SETSIZE; cpu++) {
        if (CPU_ISSET(cpu, &allowed) && CPU_ISSET(core_of[cpu], &cores)) {
            CPU_SET(cpu, &replay_cpus);
            CPU_CLR(cpu, &allowed);
        }
    }
    if (pthread_attr_setaffinity_np(arm, sizeof(allowed), &allowed) ||
        pthread_attr_setaffinity_np(replay, sizeof(replay_cpus), &replay_cpus))
        epic_die("cannot set timed thread affinity");
}

void start_timed_thread(const pthread_attr_t* attrs, const char* name, void* (*run)(void*), void* arg) {
    pthread_t started;
    if (pthread_create(&started, attrs, run, arg))
        epic_die("cannot start a thread of the timed mode");
    pthread_setname_np(started, name);
}

void report_timed_call(const ProgramInstance* pi) {
    const DeadlineStats* stats = &pi->deadlines;
    FILE* out = pi->n->timings;
    json_object* program = json_object_new_string(pi->desc->program);
    int written = fprintf(out, "{\"call\":%d,\"program\":%s,\"status\":%d,\"device_ns\":%ld,"
        "\"deadlines\":%ld,\"missed\":%ld,\"missed_ns\":%ld,\"missed_max_ns\":%ld,\"host_mhz\":%d}\n",
        pi->number, json_object_to_json_string(program), pi->status, pi->end_time - pi->start_time,
        stats->deadlines, stats->missed, stats->missed_ns, stats->missed_max_ns,
        host_value(pi->end_cpu, "cpufreq/scaling_cur_freq", 0) / 1000);
    json_object_put(program);
    if (written < 0 || fflush(out))
        epic_die("cannot write call timings");
}
