// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "epic_externs.h"

typedef struct {
  int64_t key;
  int64_t row_plus_one;
} EpicHashSlot;

static uint64_t epic_hash_slot(int64_t key, uint64_t slots) {
  uint64_t x = (uint64_t)key * 0x9E3779B97F4A7C15ull;
  return (x ^ (x >> 32)) % slots;
}

static void epic_hash_insert(EpicHashSlot *slots, uint64_t count, int64_t key, int64_t row) {
  uint64_t at = epic_hash_slot(key, count);
  while (slots[at].row_plus_one != 0)
    at = (at + 1) % count;
  slots[at].key = key;
  slots[at].row_plus_one = row + 1;
}

static int64_t epic_hash_find(const EpicHashSlot *slots, uint64_t count, int64_t key) {
  if (count == 0)
    return -1;
  uint64_t at = epic_hash_slot(key, count);
  while (slots[at].row_plus_one != 0 && slots[at].key != key)
    at = (at + 1) % count;
  return slots[at].row_plus_one - 1;
}

static int64_t epic_hash_build(int64_t *table, const int64_t *keys, const bool *mask, int64_t build_rows) {
  uint64_t count = 2 * (uint64_t)build_rows;
  int64_t built = 0;
  memset(table, 0, (size_t)count * sizeof(EpicHashSlot));
  for (int64_t i = 0; i < build_rows; ++i) {
    if (mask && !mask[i])
      continue;
    epic_hash_insert((EpicHashSlot *)table, count, keys[i], i);
    ++built;
  }
  return built;
}

int32_t hash_build_masked(int64_t *table, const int64_t *keys, const bool *mask, int64_t build_rows) {
  return (int32_t)epic_hash_build(table, keys, mask, build_rows);
}

int32_t hash_probe_masked(bool *out_mask, int32_t *out_build, const int64_t *table, const int64_t *keys,
                          const bool *mask, int64_t probe_rows, int64_t build_rows) {
  uint64_t count = 2 * (uint64_t)build_rows;
  int32_t matched = 0;
  for (int64_t i = 0; i < probe_rows; ++i) {
    out_mask[i] = false;
    if (!mask[i])
      continue;
    int64_t row = epic_hash_find((const EpicHashSlot *)table, count, keys[i]);
    if (row < 0)
      continue;
    out_mask[i] = true;
    out_build[matched++] = (int32_t)row;
  }
  return matched;
}

void hash_build(int64_t *table, const int64_t *keys, int64_t build_rows) {
  epic_hash_build(table, keys, NULL, build_rows);
}

int32_t hash_probe(int32_t *out_pos, int32_t *out_rank, const int64_t *table, const int64_t *keys,
                   const int32_t *pos, int64_t probe_rows, int64_t build_rows) {
  uint64_t count = 2 * (uint64_t)build_rows;
  int32_t matched = 0;
  for (int64_t i = 0; i < probe_rows; ++i) {
    int64_t row = epic_hash_find((const EpicHashSlot *)table, count, keys[i]);
    if (row < 0)
      continue;
    out_pos[matched] = pos[i];
    out_rank[matched++] = (int32_t)row;
  }
  return matched;
}
