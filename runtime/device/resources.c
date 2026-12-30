// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include <json-c/json.h>
#include <math.h>
#include <glib.h>
#include <string.h>

#include "resources.h"
#include "epic_die.h"

static const char* const unit_names[EPIC_NUM_UNITS] = {
#define EPIC_RT_UNIT(CONSTANT, kind, number) [number] = #kind,
#include "epic_rt_abi.def"
};

const char* unit_kind(epic_unit_id_t unit_id) {
    if (unit_id < 0 || unit_id >= EPIC_NUM_UNITS)
        epic_die("epic_rt_abi.def numbers no unit %d", unit_id);
    return unit_names[unit_id];
}

const char* memory_name(int space) { return space == EPIC_MEMORY_SLM ? "SLM" : unit_kind(space); }

static epic_unit_id_t lookup_unit_id(const char* name) {
    for (int i = 0; i < EPIC_NUM_UNITS; i++)
        if (name && !strcmp(name, unit_names[i]))
            return i;
    return -1;
}

static int resource_kind(const char* name) {
#define EPIC_RESOURCE(CONSTANT, kind) \
    if (!strcmp(name, #kind))         \
        return EPIC_RESOURCE_##CONSTANT;
#include "epic_resources.def"
    return -1;
}

static json_object* field(json_object* row, const char* key, enum json_type type) {
    json_object* value = json_object_object_get(row, key);
    return json_object_is_type(value, type) ? value : NULL;
}

static int64_t integer(json_object* row, const char* key, int64_t limit) {
    json_object* value = field(row, key, json_type_int);
    if (!value || json_object_get_int64(value) < 0 || json_object_get_uint64(value) > (uint64_t)limit)
        return -1;
    return json_object_get_int64(value);
}

static double number(json_object* row, const char* key) {
    json_object* value = json_object_object_get(row, key);
    if (!json_object_is_type(value, json_type_double) && !json_object_is_type(value, json_type_int))
        return -1;
    double n = json_object_get_double(value);
    return isfinite(n) ? n : -1;
}

static char* parse_table(json_object* spec, ResourceTable* table) {
    if (integer(spec, "timing_version", INT32_MAX) != EPIC_TIMING_VERSION)
        return g_strdup("incompatible timing version, regenerate the resource table");
    json_object* resources = field(spec, "resources", json_type_array);
    table->page_bytes = integer(spec, "page_bytes", INT64_MAX);
    if (!resources || table->page_bytes <= 0)
        return g_strdup("invalid resource table header");
    for (size_t i = 0; i < json_object_array_length(resources); i++) {
        json_object* resource = json_object_array_get_idx(resources, i);
        const char* kind = json_object_get_string(field(resource, "kind", json_type_string));
        if (!kind)
            return g_strdup("invalid resource kind");
        int k = resource_kind(kind);
        if (k < 0)
            return g_strdup_printf("resource table names kind '%s', which epic_resources.def does not", kind);
        const char* unit = json_object_get_string(field(resource, "unit", json_type_string));
        epic_unit_id_t unit_id = lookup_unit_id(unit);
        if (json_object_object_get(resource, "unit") && unit_id < 0)
            return g_strdup_printf("invalid unit for %s", kind);
        bool per_unit = k == EPIC_RESOURCE_CORE || k == EPIC_RESOURCE_LOCAL_MEMORY ||
                        k == EPIC_RESOURCE_TRANSFER_ENGINE;
        if (per_unit != (unit_id >= 0) || table->present[k][unit_id + 1])
            return g_strdup_printf("unexpected or duplicate resource %s", kind);
        table->present[k][unit_id + 1] = true;
        EpicResource* row = &table->rows[k][unit_id + 1];
        row->kind = k;
#define EPIC_RESOURCE_FIELD(type, name) \
    row->name = _Generic(row->name, double: number(resource, #name), \
        default: integer(resource, #name, sizeof(type) == 4 ? INT32_MAX : INT64_MAX)); \
    if (row->name < 0) \
        return g_strdup("invalid resource field '" #name "'");
#include "epic_resources.def"
        if ((row->rows && row->capacity > INT64_MAX / row->rows) || row->fixed * 1e9 >= 0x1p63)
            return g_strdup_printf("resource %s overflows", kind);
        row->fixed = llround(row->fixed * 1e9);
        row->rate /= 1e9;
    }
    return NULL;
}

char* read_resource_table(const char* path, ResourceTable* table) {
    json_object* spec = json_object_from_file(path);
    if (!spec)
        return g_strdup_printf("cannot read resource table %s", path);
    *table = (ResourceTable){0};
    char* error = parse_table(spec, table);
    json_object_put(spec);
    return error;
}
