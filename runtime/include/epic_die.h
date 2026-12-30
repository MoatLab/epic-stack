// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_RUNTIME_EPIC_DIE_H
#define EPIC_RUNTIME_EPIC_DIE_H

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>

__attribute__((noreturn, format(printf, 1, 2))) static inline void epic_die(const char* format, ...) {
    va_list args;
    va_start(args, format);
    fputs("epic runtime: ", stderr);
    vfprintf(stderr, format, args);
    fputc('\n', stderr);
    va_end(args);
    abort();
}

#endif
