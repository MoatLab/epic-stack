// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "epic_externs.h"

static inline int64_t rank_of(float16_t score, int64_t position) {
  int64_t magnitude = score & 0x7FFF;
  return (score & 0x8000 ? -magnitude : magnitude) * (INT64_C(1) << 32) - position;
}

static inline int32_t position_of(int64_t rank) { return (int32_t) - (uint32_t)rank; }

static void replace_root_of_min_heap(int64_t *heap, int64_t size, int64_t rank) {
  int64_t hole = 0;
  for (int64_t child = 1; child < size; child = 2 * hole + 1) {
    if (child + 1 < size && heap[child + 1] < heap[child])
      child++;
    if (rank <= heap[child])
      break;
    heap[hole] = heap[child];
    hole = child;
  }
  heap[hole] = rank;
}

void topk(int32_t *output, const float16_t *scores, int64_t k, int64_t n) {
  if (k < 0 || k > n) {
    fprintf(stderr, "topk: cannot select %lld of %lld scores\n", (long long)k, (long long)n);
    exit(2);
  }
  if (k == 0)
    return;
  int64_t *heap = malloc((size_t)k * sizeof(int64_t));
  if (heap == NULL) {
    fprintf(stderr, "topk: cannot allocate %lld ranks\n", (long long)k);
    exit(2);
  }
  for (int64_t i = 0; i < k; i++)
    heap[i] = INT64_MIN;
  for (int64_t i = 0; i < n; i++) {
    int64_t rank = rank_of(scores[i], i);
    if (rank > heap[0])
      replace_root_of_min_heap(heap, k, rank);
  }
  for (int64_t last = k - 1; last >= 0; last--) {
    output[last] = position_of(heap[0]);
    replace_root_of_min_heap(heap, last, heap[last]);
  }
  free(heap);
}
