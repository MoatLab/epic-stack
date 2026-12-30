// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_RUNTIME_EPIC_CACHE_H
#define EPIC_RUNTIME_EPIC_CACHE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  uint32_t magic;
  int32_t entries;
  int32_t row_bytes;
  int32_t buckets;
  int32_t live;
  int32_t next;
  int32_t lru;
  int64_t accesses;
  int64_t hits;
} EpicCacheHeader;

// The bytes of a cache. Aborts for dimensions no cache has.
int64_t epic_cache_bytes(int32_t entries, int32_t row_bytes);

// Returns 0. Aborts where epic_cache_bytes does or storage holds fewer bytes.
int32_t cache_init(int8_t *storage, int32_t entries, int32_t row_bytes, int64_t bytes);

int32_t cache_init_lru(int8_t *storage, int32_t entries, int32_t row_bytes, int64_t bytes);

// Copies each hit's row to its key's position in out and lists the misses with
// their positions; returns the miss count. It and cache_fill abort for a
// count outside [0, batch], a buffer too small for the cache or a mismatched
// row width. cache_fill also checks that each output position is in the batch.
int32_t cache_lookup(int8_t *out, int64_t *miss_keys, int32_t *miss_pos, int8_t *cache, const int64_t *keys,
                     int32_t count, int32_t row_bytes, int64_t batch, int64_t cache_bytes);

// Writes rows[i] to out at miss_pos[i] and caches it: over its key's row if
// cached, else in a free row, else by the selected policy (FIFO by default).
void cache_fill(int8_t *cache, const int64_t *miss_keys, const int32_t *miss_pos, const int8_t *rows,
                int32_t miss_count, int8_t *out, int32_t row_bytes, int64_t cache_bytes, int64_t batch);

int64_t epic_cache_accesses(const void *cache);
int64_t epic_cache_hits(const void *cache);

#ifdef __cplusplus
}
#endif

#endif
