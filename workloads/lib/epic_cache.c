// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "epic_cache.h"
#include "epic_die.h"
#include "epic_externs.h"
#include "epic_hash.h"

#include <string.h>

#define EPIC_CACHE_MAGIC 0x45434831u
#define EPIC_CACHE_MAX_ENTRIES (1 << 29)

typedef struct {
  int64_t slots;
  int64_t rows;
  int64_t order;
  int64_t data;
  int64_t end;
} EpicCacheOffsets;

typedef struct {
  EpicCacheHeader *head;
  uint64_t *slots;
  int32_t *rows;
  int32_t *order;
  int32_t *prev;
  int32_t *next;
  int8_t *data;
} EpicCacheView;

static int64_t align8(int64_t bytes) { return (bytes + 7) & ~(int64_t)7; }

static EpicCacheHeader empty_header(int32_t entries, int32_t row_bytes) {
  if (entries <= 0 || entries > EPIC_CACHE_MAX_ENTRIES || row_bytes <= 0)
    epic_die("no cache holds %d rows of %d bytes", entries, row_bytes);
  int32_t buckets = 1;
  while (buckets < 2 * entries)
    buckets *= 2;
  return (EpicCacheHeader){.magic = EPIC_CACHE_MAGIC,
                           .entries = entries,
                           .row_bytes = row_bytes,
                           .buckets = buckets};
}

static EpicCacheOffsets offsets_of(const EpicCacheHeader *head) {
  EpicCacheOffsets at;
  at.slots = align8((int64_t)sizeof(EpicCacheHeader));
  at.rows = align8(at.slots + head->buckets * (int64_t)sizeof(uint64_t));
  at.order = align8(at.rows + head->buckets * (int64_t)sizeof(int32_t));
  at.data = align8(at.order + 3LL * head->entries * sizeof(int32_t));
  at.end = at.data + (int64_t)head->entries * head->row_bytes;
  return at;
}

int64_t epic_cache_bytes(int32_t entries, int32_t row_bytes) {
  EpicCacheHeader head = empty_header(entries, row_bytes);
  return offsets_of(&head).end;
}

static EpicCacheView view_of(int8_t *storage, int64_t bytes, int32_t row_bytes) {
  if (bytes < (int64_t)sizeof(EpicCacheHeader))
    epic_die("cache buffer too short for its header");
  EpicCacheHeader *head = (EpicCacheHeader *)storage;
  if (head->magic != EPIC_CACHE_MAGIC)
    epic_die("the buffer holds no cache that cache_init laid out");
  if (row_bytes <= 0 || head->row_bytes != row_bytes)
    epic_die("cache row width %d, expected %d", head->row_bytes, row_bytes);
  EpicCacheOffsets at = offsets_of(head);
  if (at.end > bytes)
    epic_die("cache buffer too short for its rows");
  return (EpicCacheView){.head = head,
                         .slots = (uint64_t *)(storage + at.slots),
                         .rows = (int32_t *)(storage + at.rows),
                         .order = (int32_t *)(storage + at.order),
                         .prev = (int32_t *)(storage + at.order) + head->entries,
                         .next = (int32_t *)(storage + at.order) + 2 * head->entries,
                         .data = storage + at.data};
}

int32_t cache_init(int8_t *storage, int32_t entries, int32_t row_bytes, int64_t bytes) {
  EpicCacheHeader head = empty_header(entries, row_bytes);
  int64_t needed = offsets_of(&head).end;
  if (bytes < needed)
    epic_die("cache_init: a cache of %lld bytes in a buffer of %lld", (long long)needed, (long long)bytes);
  memset(storage, 0, (size_t)needed);
  *(EpicCacheHeader *)storage = head;
  return 0;
}

int32_t cache_init_lru(int8_t *storage, int32_t entries, int32_t row_bytes, int64_t bytes) {
  cache_init(storage, entries, row_bytes, bytes);
  EpicCacheView view = view_of(storage, bytes, row_bytes);
  view.head->lru = 1;
  for (int32_t i = 0; i < entries; i++) {
    view.next[i] = (i + 1) % entries;
    view.prev[view.next[i]] = i;
  }
  return 0;
}

// Free rows precede the live rows in the circular eviction order.
static void touch(EpicCacheView *view, int32_t row) {
  if (!view->head->lru)
    return;
  int32_t first = view->head->next;
  if (first == row) {
    view->head->next = view->next[row];
    return;
  }
  view->prev[view->next[row]] = view->prev[row];
  view->next[view->prev[row]] = view->next[row];
  int32_t last = view->prev[first];
  view->next[last] = row;
  view->prev[row] = last;
  view->next[row] = first;
  view->prev[first] = row;
}

static int32_t probe(const EpicCacheView *view, uint64_t key, int *found) {
  uint32_t mask = (uint32_t)view->head->buckets - 1u;
  uint32_t at = (uint32_t)epic_splitmix64(key) & mask;
  while (view->slots[at] != 0 && view->slots[at] != key + 1)
    at = (at + 1u) & mask;
  *found = view->slots[at] != 0;
  return (int32_t)at;
}

int32_t cache_lookup(int8_t *out, int64_t *miss_keys, int32_t *miss_pos, int8_t *cache, const int64_t *keys,
                     int32_t count, int32_t row_bytes, int64_t batch, int64_t cache_bytes) {
  EpicCacheView view = view_of(cache, cache_bytes, row_bytes);
  if (count < 0 || count > batch)
    epic_die("cache_lookup: %d keys", count);

  int32_t misses = 0;
  for (int32_t i = 0; i < count; i++) {
    view.head->accesses++;
    int found = 0;
    int32_t at = probe(&view, (uint64_t)keys[i], &found);
    if (found) {
      view.head->hits++;
      touch(&view, view.rows[at]);
      memcpy((int8_t *)out + (int64_t)i * row_bytes, view.data + (int64_t)view.rows[at] * row_bytes,
             (size_t)row_bytes);
      continue;
    }
    miss_keys[misses] = keys[i];
    miss_pos[misses] = i;
    misses++;
  }
  return misses;
}

void cache_fill(int8_t *cache, const int64_t *miss_keys, const int32_t *miss_pos, const int8_t *rows,
                int32_t miss_count, int8_t *out, int32_t row_bytes, int64_t cache_bytes, int64_t batch) {
  EpicCacheView view = view_of(cache, cache_bytes, row_bytes);
  if (miss_count < 0 || miss_count > batch)
    epic_die("cache_fill: %d misses", miss_count);

  for (int32_t i = 0; i < miss_count; i++) {
    if (miss_pos[i] < 0 || miss_pos[i] >= batch)
      epic_die("cache_fill: invalid position %d", miss_pos[i]);
    const int8_t *row = rows + (int64_t)i * row_bytes;
    memcpy((int8_t *)out + (int64_t)miss_pos[i] * row_bytes, row, (size_t)row_bytes);

    int found = 0;
    int32_t at = probe(&view, (uint64_t)miss_keys[i], &found);
    if (found) {
      touch(&view, view.rows[at]);
      memcpy(view.data + (int64_t)view.rows[at] * row_bytes, row, (size_t)row_bytes);
      continue;
    }
    int32_t row_index = view.head->next;
    view.head->next = view.head->lru ? view.next[row_index] : (row_index + 1) % view.head->entries;
    if (view.head->live < view.head->entries) {
      view.head->live++;
    } else {
      int32_t evicted = view.order[row_index];
      view.slots[evicted] = 0;
      uint32_t mask = (uint32_t)view.head->buckets - 1u;
      uint32_t scan = ((uint32_t)evicted + 1u) & mask;
      while (view.slots[scan] != 0) {
        uint64_t held = view.slots[scan];
        int32_t held_row = view.rows[scan];
        view.slots[scan] = 0;
        int again = 0;
        int32_t to = probe(&view, held - 1, &again);
        view.slots[to] = held;
        view.rows[to] = held_row;
        view.order[held_row] = to;
        scan = (scan + 1u) & mask;
      }
      at = probe(&view, (uint64_t)miss_keys[i], &found);
    }
    view.slots[at] = (uint64_t)miss_keys[i] + 1;
    view.rows[at] = row_index;
    view.order[row_index] = at;
    memcpy(view.data + (int64_t)row_index * row_bytes, row, (size_t)row_bytes);
  }
}

int64_t epic_cache_accesses(const void *cache) {
  return ((const EpicCacheHeader *)cache)->accesses;
}

int64_t epic_cache_hits(const void *cache) {
  return ((const EpicCacheHeader *)cache)->hits;
}

int32_t row_cache_lookup(float *result0, int64_t *result1, int32_t *result2,
                         int8_t *cache, const int64_t *keys, int32_t count,
                         int64_t lookups, int64_t cache_bytes) {
  return cache_lookup((int8_t *)result0, result1, result2, cache, keys, count,
                      64 * sizeof(float), lookups, cache_bytes);
}

void row_cache_fill(int8_t *cache, const int64_t *miss_keys,
                    const int32_t *miss_pos, const float *rows,
                    int32_t miss_count, float *out, int64_t cache_bytes,
                    int64_t lookups) {
  cache_fill(cache, miss_keys, miss_pos, (const int8_t *)rows, miss_count,
             (int8_t *)out, 64 * sizeof(float), cache_bytes, lookups);
}
