// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include <err.h>

#include "bbssd/ftl.h"
#include "epic_die.h"
#include "device_memory.h"
#include "commands.h"
#include "replay.h"
#include "resources.h"
#include "controller.h"
#include "scheduler.h"
#include "timing.h"

char* load_resources(Controller* n, const char* path, bool timed) {
    static ResourceTable model;
    n->timed = timed;
    n->resources = path ? &model : NULL;
    ResourceTable* table = n->resources;
    if (path) {
        char* error = read_resource_table(path, table);
        if (error)
            return error;
    }
    if (!timed)
        return NULL;
    if (!table)
        return g_strdup("timed mode: a resource table is required");
    if (table->page_bytes != FLASH_PAGE_BYTES)
        return g_strdup_printf("timed mode: pages of %ld bytes; this runtime's are %d",
                               table->page_bytes, FLASH_PAGE_BYTES);
    const EpicResource* cores = unit_resource(table, EPIC_RESOURCE_CORE, EPIC_UNIT_ARM);
    if (!cores || cores->rows < 1 || cores->rows > UINT8_MAX)
        return g_strdup_printf("timed mode: the ARM cores are 1 to %d", UINT8_MAX);
    const EpicResource* dies = machine_resource(table, EPIC_RESOURCE_DIES);
    const EpicResource* bus = machine_resource(table, EPIC_RESOURCE_BUS);
    const EpicResource* slm = machine_resource(table, EPIC_RESOURCE_SLM_PORT);
    const EpicResource* link = machine_resource(table, EPIC_RESOURCE_HOST_LINK);
    const EpicResource* ftl = machine_resource(table, EPIC_RESOURCE_FTL_QUEUE);
    if (!dies || !bus || !slm || !link || !ftl)
        return g_strdup("timed mode requires dies, bus, slm_port, host_link and ftl_queue");
    if (!bus->rows || bus->rows != dies->rows || !dies->servers || !dies->queue ||
        !bus->rate || !slm->rate || !link->rate)
        return g_strdup("invalid NAND geometry or zero bandwidth in resource table");
    table->nand = (struct ssdparams){
        .nchs = bus->rows,
        .page_bytes = table->page_bytes,
        .luns_per_ch = dies->servers,
        .pg_rd_lat = dies->fixed,
        .die_pages = dies->queue,
        .bus = bus,
    };
    if (ftl->servers < 1 || ftl->servers > MAX_PENDING)
        return g_strdup_printf("timed mode: the FTL holds %d reads; this runtime counts 1 to %d",
                               ftl->servers, MAX_PENDING);
    n->ftl_depth = ftl->servers;
    n->ftl_ns = ftl->fixed;
    n->num_rt = cores->rows;
    return NULL;
}

static void configure_replay(Controller* n, const char* trace) {
    if (!n->timed)
        errx(2, "EPIC_HOST_TRACE requires timed mode");
    const char* threads = getenv("EPIC_HOST_REPLAY_THREADS");
    guint64 count = 4;
    if (threads && !g_ascii_string_to_unsigned(threads, 10, 1, 64, &count, NULL))
        errx(2, "EPIC_HOST_REPLAY_THREADS must be between 1 and 64");
    n->num_replay = count;
    init_replay(n, trace);
    const ResourceTable* table = n->resources;
    for (int unit_id = 0; unit_id < EPIC_NUM_UNITS; unit_id++) {
        const EpicResource* engine = unit_resource(table, EPIC_RESOURCE_TRANSFER_ENGINE, unit_id);
        if (!engine || !engine->rows)
            continue;
        const EpicResource* local = unit_resource(table, EPIC_RESOURCE_LOCAL_MEMORY, unit_id);
        if (!local || !local->rate || !local->capacity || local->rows != engine->rows)
            errx(2, "invalid local memory for %s replay", unit_kind(unit_id));
        if (!engine->servers || engine->servers > MAX_PENDING - engine->queue)
            errx(2, "invalid transfer descriptor count for %s", unit_kind(unit_id));
        add_replay_unit(n, unit_id, engine->rows, (ReplayTimes){engine, local});
    }
}

void configure_device(Controller* n) {
    const char* grouping = getenv("EPIC_HOST_PPN_GROUPING");
    if (n->timed) {
        n->ssd = ssd_init(&n->resources->nand);
        n->dram_bus = epic_bus_new(machine_resource(n->resources, EPIC_RESOURCE_SLM_PORT)->rate);
        n->pcie_bus = epic_bus_new(machine_resource(n->resources, EPIC_RESOURCE_HOST_LINK)->rate);
        const char* path = getenv("EPIC_HOST_TIMINGS");
        if (path && !(n->timings = fopen(path, "w")))
            err(2, "cannot open timing output %s", path);
        n->grouping = ROTATE;
        n->channels = n->ssd->sp.nchs;
    } else if (!grouping || !strcmp(grouping, "interleave")) {
        n->grouping = INTERLEAVE;
    } else if (!strcmp(grouping, "block")) {
        n->grouping = BLOCK;
    } else if (!strcmp(grouping, "rotate") || !strcmp(grouping, "channel")) {
        n->grouping = !strcmp(grouping, "rotate") ? ROTATE : SHUFFLE;
        const EpicResource* dies = n->resources ? machine_resource(n->resources, EPIC_RESOURCE_DIES) : NULL;
        if (!dies || !dies->rows)
            epic_die("EPIC_HOST_PPN_GROUPING=%s requires NAND geometry in the resource table", grouping);
        n->channels = dies->rows;
    } else {
        epic_die("invalid EPIC_HOST_PPN_GROUPING=%s", grouping);
    }
    const char* trace = getenv("EPIC_HOST_TRACE");
    if (trace)
        configure_replay(n, trace);
}

void start_device(Controller* n) {
    if (!n->timed)
        n->num_rt = 1;
    init_memory(n);
    epic_init_programs(n);
    epic_init_objects(n);
    init_rt_rings(n);
    if (n->timed)
        init_rt_threads(n);
}
