// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_DEVICE_RESOURCES_H
#define EPIC_DEVICE_RESOURCES_H

#include "epic_rt.h"

// Monotonic timestamps can exceed the exact integer range of a double.
#define EPIC_TIME_T epic_ns_t
#include "epic_timing.h"

struct ssdparams {
    int luns_per_ch;
    int nchs;
    int page_bytes;
    uint32_t die_pages;
    int64_t pg_rd_lat;
    const EpicResource *bus;
};

typedef struct ResourceTable {
    struct ssdparams nand;
    epic_bytes_t page_bytes;
    EpicResource rows[EPIC_NUM_RESOURCE_KINDS][EPIC_NUM_UNITS + 1];
    bool present[EPIC_NUM_RESOURCE_KINDS][EPIC_NUM_UNITS + 1];
} ResourceTable;

const char* unit_kind(epic_unit_id_t unit_id);
const char* memory_name(int space);
char* read_resource_table(const char* path, ResourceTable* table);

static inline const EpicResource* unit_resource(const ResourceTable* table, int kind, epic_unit_id_t unit_id) {
    return table->present[kind][unit_id + 1] ? &table->rows[kind][unit_id + 1] : NULL;
}

static inline const EpicResource* machine_resource(const ResourceTable* table, int kind) {
    return unit_resource(table, kind, -1);
}

#endif
