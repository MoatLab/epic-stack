// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_RUNTIME_EPIC_HASH_H
#define EPIC_RUNTIME_EPIC_HASH_H

#include <stdint.h>

// The SplitMix64 finalizer (Steele, Lea and Flood, OOPSLA 2014).
static inline uint64_t epic_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

#endif
