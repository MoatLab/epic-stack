// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef __FEMU_FTL_H
#define __FEMU_FTL_H

#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>

#include "resources.h"
#include "epic_device.h"

struct ssd_channel {
    _Alignas(64) pthread_spinlock_t lock;
    int64_t next_ch_avail_time;
    EpicFlashDie *lun;
};

struct ssd {
    struct ssdparams sp;
    struct ssd_channel *ch;
};

struct ppa {
    int ch;
    int lun;
    uint64_t pg;
};

struct ssd *ssd_init(const struct ssdparams *spp);

static inline struct ppa get_maptbl_ent(const struct ssd* ssd, uint64_t lpn) {
    uint64_t of_ch = lpn / ssd->sp.nchs;
    return (struct ppa){.ch = epic_flash_channel(lpn, ssd->sp.nchs),
                        .lun = epic_flash_die(lpn, ssd->sp.nchs, ssd->sp.luns_per_ch),
                        .pg = of_ch / ssd->sp.luns_per_ch};
}

typedef struct FlashTransfer {
    int64_t start;
    int64_t end;
} FlashTransfer;

FlashTransfer ssd_read_seq(struct ssd *ssd, uint64_t offset, uint64_t bytes, int64_t stime);

uint64_t ssd_nand(struct ssd *ssd, EpicNandOp op, int channel, int die, int64_t start, int64_t duration,
                  uint64_t *channel_free, uint64_t *die_free);

void ssd_sense(struct ssd *ssd, struct ppa ppa, int64_t stime);
FlashTransfer ssd_transfer(struct ssd *ssd, struct ppa ppa, uint64_t bytes, int64_t stime);

#endif
