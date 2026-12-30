// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_DEVICE_MEMORY_H
#define EPIC_DEVICE_MEMORY_H

#include <glib.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "epic_rt.h"

struct Controller;

typedef struct Block {
    char* base;
    size_t bytes;
    int space;
} Block;

void destroy_block(gpointer value);

typedef struct {
    GMutex lock;
    GArray* gaps;
} SpanPool;

void init_spans(SpanPool* pool, size_t capacity);
size_t take_span(SpanPool* pool, size_t bytes, size_t alignment, uintptr_t base);
void give_span(SpanPool* pool, size_t start, size_t bytes);
size_t span_end(SpanPool* pool, size_t capacity);

void init_memory(struct Controller* n);
bool replay_staging(const void* address);
bool flash_pages(const void* address);
void* alloc_block(size_t bytes, size_t alignment, int space);
void free_block(void* block, size_t bytes, int space);

typedef struct GlobalObjTable GlobalObjTable;

typedef enum {
    Obj_Uploading,
    Obj_Not_Ready,
    Obj_Ready,
    Obj_Failed,
} CsdObjState;

typedef struct {
    GlobalObjTable* table;
    uint64_t key;
    uint64_t buf_num_bytes;
    char* buf;
    int space;
    uint64_t received;

    SpanPool* owned_pages;
    uint64_t file_size;
    uint64_t* sr_offset;
    uint32_t nr;
    uint32_t first_extent;

    int ref_count;
    bool active;
    bool consume_on_read;
    atomic_int state;
    _Atomic(struct ProgramInstance*) holder;
} CsdObj;

bool alloc_content(CsdObj* obj);
void free_content(CsdObj* obj);

GlobalObjTable* init_global_obj_table(void);
CsdObj* create_object(GlobalObjTable* table, uint64_t key, int space, CsdObjState state);
CsdObj* acquire_object(GlobalObjTable* table, uint64_t key, bool uploading);
void release_object(CsdObj* obj, bool retire);
bool deactivate_global_obj(GlobalObjTable* table, uint64_t key);

#endif
