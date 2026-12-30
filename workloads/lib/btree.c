// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include <stdint.h>

#include "epic_externs.h"

// A node is 512 i64 words, word 0 its entry count. An inner node follows with
// (exclusive key bound, child node index) pairs, the last bound unread; a leaf
// follows with entries of one key and VALUE_WORDS value words.
#define VALUE_WORDS 8
#define LEAF_ENTRY_WORDS (1 + VALUE_WORDS)
#define ABSENT (-1)

int64_t btree_child(const int64_t *node, int64_t key) {
  int64_t count = node[0];
  for (int64_t entry = 0; entry + 1 < count; entry++)
    if (key < node[1 + 2 * entry])
      return node[2 + 2 * entry];
  return node[2 + 2 * (count - 1)];
}

void btree_value(int64_t *result0, const int64_t *node, int64_t key) {
  for (int64_t entry = 0; entry < node[0]; entry++) {
    const int64_t *held = node + 1 + LEAF_ENTRY_WORDS * entry;
    if (held[0] != key)
      continue;
    for (int word = 0; word < VALUE_WORDS; word++)
      result0[word] = held[1 + word];
    return;
  }
  for (int word = 0; word < VALUE_WORDS; word++)
    result0[word] = ABSENT;
}
