// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_HOST_H
#define EPIC_HOST_H

#include <sys/stat.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <stdint.h>
#include <errno.h>

#include "epic_csd.h"

// The bytes one command's buffer may hold on the device of `nvme_fd`, at least
// EPIC_CSD_MIN_TRANSFER. A larger transfer is several commands.
#define EPIC_SIM_MAX_TRANSFER 16384
uint32_t epic_csd_max_transfer(void);

int submit_command(int fd, const NvmeCmd* cmd, EpicCsdCompletion* done);

static inline uint64_t submit_and_wait(int nvme_fd, const NvmeCmd* cmd) {
    EpicCsdCompletion done;
    if (submit_command(nvme_fd, cmd, &done))
        return EPIC_CSD_FAILED;
    epic_csd_wait(&done);
    return done.res64;
}

static inline int send_cmd(int nvme_fd, const NvmeCmd* cmd) {
    return submit_and_wait(nvme_fd, cmd) == EPIC_CSD_FAILED ? -1 : 0;
}

typedef struct {
    uint64_t total, max;
    uint64_t offset, len;
    uint64_t first;
} Pieces;

static inline Pieces first_piece(uint64_t total, uint64_t max) {
    return (Pieces){ .total = total, .max = max, .len = total < max ? total : max };
}

static inline bool next_piece(Pieces* p, uint64_t res) {
    if (res == EPIC_CSD_FAILED)
        return false;
    if (p->offset == 0)
        p->first = res;
    p->offset += p->len;
    uint64_t left = p->total - p->offset;
    p->len = left < p->max ? left : p->max;
    return left > 0;
}

int open_input(const char* path, struct stat* st);
void* map_file(int fd, uint64_t bytes, const char* path);

uint64_t register_file_fd(int nvme_fd, int fd, const char* path, const struct stat* st);
uint64_t register_file_extents(int nvme_fd, const SrEntryDesc* extents, uint32_t nr, uint64_t bytes);

size_t epic_host_flash_bytes(void);
uint64_t epic_host_flash_array(const void* data, epic_bytes_t bytes);

#endif
