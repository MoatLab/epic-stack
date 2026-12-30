// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "device_memory.h"

#include <assert.h>
#include <malloc.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "controller.h"
#include "epic_die.h"
#include "resources.h"

static epic_bytes_t local_capacity[EPIC_NUM_UNITS] = { [0 ... EPIC_NUM_UNITS - 1] = INT64_MAX };
static _Atomic epic_bytes_t local_used[EPIC_NUM_UNITS];

typedef struct {
    size_t start, end;
} Span;

static SpanPool slm_pool;
static char* slm;
static char* staging;
static char* pages;
static size_t capacity;

void init_memory(Controller* n) {
    const ResourceTable* table = n->resources;
    const EpicResource* port = table ? machine_resource(table, EPIC_RESOURCE_SLM_PORT) : NULL;
    if (port && port->capacity <= 0)
        epic_die("SLM capacity must be positive");
    capacity = port ? port->capacity : 2LL << 30;
    slm = mmap(NULL, capacity, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
    if (slm == MAP_FAILED)
        epic_die("cannot allocate %zu bytes of SLM", capacity);
    // The same offsets in this inaccessible range charge SLM capacity without storing replay payloads.
    if (n->replay) {
        staging = mmap(NULL, capacity, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (staging == MAP_FAILED)
            epic_die("cannot reserve replay addresses");
    }
    if (n->flash.data && n->flash.fd >= 0 && sysconf(_SC_PAGESIZE) == FLASH_PAGE_BYTES) {
        pages = mmap(NULL, capacity, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (pages == MAP_FAILED)
            epic_die("cannot reserve flash input addresses");
    }
    init_spans(&slm_pool, capacity);
    for (int i = 0; table && i < EPIC_NUM_UNITS; i++) {
        const EpicResource* row = unit_resource(table, EPIC_RESOURCE_LOCAL_MEMORY, i);
        if (row)
            local_capacity[i] = row->rows * row->capacity;
    }
}

bool replay_staging(const void* address) {
    return staging && (uintptr_t)address - (uintptr_t)staging < capacity;
}

bool flash_pages(const void* address) {
    return pages && (uintptr_t)address - (uintptr_t)pages < capacity;
}

void init_spans(SpanPool* pool, size_t size) {
    pool->gaps = g_array_new(false, false, sizeof(Span));
    give_span(pool, 0, size);
}

static void carve(GArray* gaps, guint i, size_t start, size_t end) {
    Span* gap = &g_array_index(gaps, Span, i);
    Span prefix = {gap->start, start};
    gap->start = end;
    if (gap->start >= gap->end)
        g_array_remove_index(gaps, i);
    if (prefix.start < start)
        g_array_insert_val(gaps, i, prefix);
}

size_t span_end(SpanPool* pool, size_t capacity) {
    g_autoptr(GMutexLocker) lock = g_mutex_locker_new(&pool->lock);
    if (!pool->gaps->len)
        return capacity;
    Span last = g_array_index(pool->gaps, Span, pool->gaps->len - 1);
    return last.end == capacity ? last.start : capacity;
}

size_t take_span(SpanPool* pool, size_t bytes, size_t alignment, uintptr_t base) {
    if (!alignment || (alignment & (alignment - 1)))
        epic_die("unsupported alignment %zu", alignment);
    g_autoptr(GMutexLocker) lock = g_mutex_locker_new(&pool->lock);
    for (guint i = 0; i < pool->gaps->len; i++) {
        Span gap = g_array_index(pool->gaps, Span, i);
        size_t start = gap.start + (-(base + gap.start) & (alignment - 1));
        if (start < gap.end && bytes <= gap.end - start) {
            carve(pool->gaps, i, start, start + bytes);
            return start;
        }
    }
    return SIZE_MAX;
}

void give_span(SpanPool* pool, size_t start, size_t bytes) {
    if (!bytes)
        return;
    g_autoptr(GMutexLocker) lock = g_mutex_locker_new(&pool->lock);
    GArray* available = pool->gaps;
    Span span = {start, start + bytes};
    guint i = 0;
    while (i < available->len && g_array_index(available, Span, i).end < start)
        i++;
    while (i < available->len) {
        Span gap = g_array_index(available, Span, i);
        if (gap.start > span.end)
            break;
        span.start = MIN(span.start, gap.start);
        span.end = MAX(span.end, gap.end);
        g_array_remove_index(available, i);
    }
    g_array_insert_val(available, i, span);
}

static bool take_local_bytes(epic_unit_id_t unit_id, size_t bytes) {
    epic_bytes_t used = atomic_load(&local_used[unit_id]);
    do {
        if ((int64_t)bytes > local_capacity[unit_id] - used)
            return false;
    } while (!atomic_compare_exchange_weak(&local_used[unit_id], &used, used + (int64_t)bytes));
    return true;
}

void* alloc_block(size_t bytes, size_t alignment, int space) {
    if (space == EPIC_MEMORY_SLM || space == EPIC_MEMORY_STAGING || space == EPIC_MEMORY_FLASH_PAGES) {
        char* base = space == EPIC_MEMORY_STAGING && staging ? staging : slm;
        // Small rings of random page reads cost more to remap than to copy.
        if (space == EPIC_MEMORY_FLASH_PAGES && pages && bytes >= (1u << 20)) {
            if (bytes % FLASH_PAGE_BYTES)
                epic_die("partial page in a flash input allocation");
            alignment = MAX(alignment, FLASH_PAGE_BYTES);
            base = pages;
        }
        size_t offset = take_span(&slm_pool, MAX(bytes, 1), alignment, (uintptr_t)base);
        return offset == SIZE_MAX ? NULL : base + offset;
    }
    if (!take_local_bytes(space, bytes))
        return NULL;
    void* block = memalign(alignment, MAX(bytes, 1));
    if (!block)
        atomic_fetch_sub(&local_used[space], (int64_t)bytes);
    return block;
}

void free_block(void* block, size_t bytes, int space) {
    if (space == EPIC_MEMORY_SLM || space == EPIC_MEMORY_STAGING || space == EPIC_MEMORY_FLASH_PAGES) {
        char* base = flash_pages(block) ? pages : replay_staging(block) ? staging : slm;
        give_span(&slm_pool, (char*)block - base, MAX(bytes, 1));
    } else {
        atomic_fetch_sub(&local_used[space], (int64_t)bytes);
        free(block);
    }
}

void destroy_block(gpointer value) {
    Block* block = value;
    free_block(block->base, block->bytes, block->space);
    g_free(block);
}

struct GlobalObjTable {
    GHashTable* map;
    pthread_spinlock_t lock;
};

bool alloc_content(CsdObj* obj) {
    obj->buf = alloc_block(obj->buf_num_bytes, _Alignof(max_align_t), obj->space);
    if (!obj->buf)
        return false;
    if (obj->state != Obj_Uploading)
        memset(obj->buf, 0, obj->buf_num_bytes);
    return true;
}

void free_content(CsdObj* obj) {
    if (obj->owned_pages) {
        const SrEntryDesc* extent = (const SrEntryDesc*)obj->buf;
        give_span(obj->owned_pages, extent->slba / FLASH_PAGE_BLOCKS, extent->rpars.nlb / FLASH_PAGE_BLOCKS);
    }
    if (obj->buf)
        free_block(obj->buf, obj->buf_num_bytes, obj->space);
    obj->buf = NULL;
    free(obj->sr_offset);
    obj->sr_offset = NULL;
}

GlobalObjTable* init_global_obj_table(void) {
    GlobalObjTable* table = g_new0(GlobalObjTable, 1);
    table->map = g_hash_table_new(g_int64_hash, g_int64_equal);
    pthread_spin_init(&table->lock, PTHREAD_PROCESS_PRIVATE);
    return table;
}

CsdObj* create_object(GlobalObjTable* table, uint64_t key, int space, CsdObjState state) {
    pthread_spin_lock(&table->lock);
    if (g_hash_table_contains(table->map, &key)) {
        pthread_spin_unlock(&table->lock);
        return NULL;
    }
    CsdObj* obj = g_new0(CsdObj, 1);
    obj->key = key;
    obj->table = table;
    obj->space = space;
    obj->state = state;
    obj->ref_count = 1;
    obj->active = true;
    g_hash_table_insert(table->map, &obj->key, obj);
    pthread_spin_unlock(&table->lock);
    return obj;
}

CsdObj* acquire_object(GlobalObjTable* table, uint64_t key, bool uploading) {
    pthread_spin_lock(&table->lock);
    CsdObj* obj = g_hash_table_lookup(table->map, &key);
    if (obj && obj->active && (obj->state == Obj_Uploading) == uploading)
        obj->ref_count++;
    else
        obj = NULL;
    pthread_spin_unlock(&table->lock);
    return obj;
}

static void unlock_and_collect(CsdObj* obj) {
    GlobalObjTable* table = obj->table;
    bool unused = !obj->active && !obj->ref_count;
    if (unused)
        g_hash_table_remove(table->map, &obj->key);
    pthread_spin_unlock(&table->lock);
    if (unused) {
        free_content(obj);
        g_free(obj);
    }
}

void release_object(CsdObj* obj, bool retire) {
    pthread_spin_lock(&obj->table->lock);
    assert(obj->ref_count > 0);
    if (retire)
        obj->active = false;
    obj->ref_count--;
    unlock_and_collect(obj);
}

bool deactivate_global_obj(GlobalObjTable* table, uint64_t key) {
    pthread_spin_lock(&table->lock);
    CsdObj* obj = g_hash_table_lookup(table->map, &key);
    if (!obj || !obj->active) {
        pthread_spin_unlock(&table->lock);
        return false;
    }
    obj->active = false;
    unlock_and_collect(obj);
    return true;
}
