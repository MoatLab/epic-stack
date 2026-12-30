// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include <math.h>
#include <stdlib.h>
#include <sys/param.h>

#include "epic_die.h"
#include "ftl.h"

struct ssd* ssd_init(const struct ssdparams* spp) {
    struct ssd* ssd = malloc(sizeof(*ssd));
    struct ssd_channel* ch = aligned_alloc(64, spp->nchs * sizeof(*ch));
    if (!ssd || !ch)
        epic_die("cannot hold a flash model of %d channels", spp->nchs);
    for (int i = 0; i < spp->nchs; i++) {
        pthread_spin_init(&ch[i].lock, PTHREAD_PROCESS_PRIVATE);
        ch[i].next_ch_avail_time = 0;
        ch[i].lun = calloc(spp->luns_per_ch, sizeof(EpicFlashDie));
        if (!ch[i].lun)
            epic_die("cannot hold a channel of %d dies", spp->luns_per_ch);
    }
    *ssd = (struct ssd){.sp = *spp, .ch = ch};
    return ssd;
}

static int64_t page_bus_time(const struct ssdparams* spp, uint64_t bytes) {
    return llround(epic_page_bus_time(spp->bus, bytes));
}

static FlashTransfer channel_read(const struct ssdparams* spp, struct ssd_channel* ch, int first_lun,
                                  int64_t nr, int64_t stime) {
    int64_t luns = spp->luns_per_ch, rd = spp->pg_rd_lat;
    int64_t xfer = page_bus_time(spp, spp->page_bytes);
    FlashTransfer out;

    pthread_spin_lock(&ch->lock);
    out.start = MAX(MAX(ch->lun[first_lun].free_at, stime) + rd,
                    ch->next_ch_avail_time);
    out.end = ch->next_ch_avail_time + nr * xfer;
    for (int64_t i = 0; i < MIN(luns, nr); i++) {
        EpicFlashDie *lun = &ch->lun[(first_lun + i) % luns];
        int64_t last = (nr - 1 - i) / luns;
        int64_t sensed = MAX(lun->free_at, stime) + rd;
        lun->free_at = sensed + last * rd;
        lun->sensing.valid = lun->sensed.valid = false;
        int64_t first_end = sensed + (nr - i) * xfer;
        out.end = MAX(out.end, first_end);
        if (last > 0) {
            int64_t last_end = sensed + last * rd + (nr - i - last * luns) * xfer;
            out.end = MAX(out.end, last_end);
        }
    }
    ch->next_ch_avail_time = out.end;
    pthread_spin_unlock(&ch->lock);
    return out;
}

FlashTransfer ssd_read_seq(struct ssd* ssd, uint64_t offset, uint64_t bytes, int64_t stime) {
    const struct ssdparams* spp = &ssd->sp;
    uint64_t nchs = spp->nchs, page = spp->page_bytes;
    if (!bytes)
        return (FlashTransfer){stime, stime};
    uint64_t first = offset / page, last = (offset + bytes - 1) / page;
    uint64_t nr_pages = last - first + 1;
    FlashTransfer all = {.start = INT64_MAX};

    for (uint64_t i = 0; i < MIN(nchs, nr_pages); i++) {
        uint64_t nr = (nr_pages - 1 - i) / nchs + 1;
        struct ppa ppa = get_maptbl_ent(ssd, first + i);
        FlashTransfer one = channel_read(spp, &ssd->ch[ppa.ch], ppa.lun, nr, stime);
        all.start = MIN(all.start, one.start);
        all.end = MAX(all.end, one.end);
    }
    return all;
}

uint64_t ssd_nand(struct ssd* ssd, EpicNandOp op, int channel, int die, int64_t start, int64_t duration,
                  uint64_t* channel_free, uint64_t* die_free) {
    struct ssd_channel* ch = &ssd->ch[channel];
    EpicFlashDie* lun = &ch->lun[die];
    int64_t xfer = page_bus_time(&ssd->sp, ssd->sp.page_bytes);
    pthread_spin_lock(&ch->lock);
    lun->sensing.valid = lun->sensed.valid = false;
    if (op == EPIC_NAND_PROGRAM) {
        epic_serve(&ch->next_ch_avail_time, start, xfer);
        start = ch->next_ch_avail_time;
    }
    epic_serve(&lun->free_at, start, op == EPIC_NAND_READ ? ssd->sp.pg_rd_lat : duration);
    if (op == EPIC_NAND_READ)
        epic_serve(&ch->next_ch_avail_time, lun->free_at, xfer);
    *channel_free = ch->next_ch_avail_time;
    *die_free = lun->free_at;
    pthread_spin_unlock(&ch->lock);
    return op == EPIC_NAND_READ ? *channel_free : *die_free;
}

void ssd_sense(struct ssd* ssd, struct ppa ppa, int64_t stime) {
    struct ssd_channel* ch = &ssd->ch[ppa.ch];

    pthread_spin_lock(&ch->lock);
    epic_flash_die_sense(&ch->lun[ppa.lun], ppa.pg, ssd->sp.pg_rd_lat, stime);
    pthread_spin_unlock(&ch->lock);
}

FlashTransfer ssd_transfer(struct ssd* ssd, struct ppa ppa, uint64_t bytes, int64_t stime) {
    const struct ssdparams* spp = &ssd->sp;
    struct ssd_channel* ch = &ssd->ch[ppa.ch];
    int64_t xfer = page_bus_time(spp, bytes);

    pthread_spin_lock(&ch->lock);
    int64_t ready = epic_flash_die_take(&ch->lun[ppa.lun], ppa.pg, spp->pg_rd_lat, stime);
    FlashTransfer out = {.start = epic_serve(&ch->next_ch_avail_time, MAX(ready, stime), xfer)};
    out.end = ch->next_ch_avail_time;
    pthread_spin_unlock(&ch->lock);
    return out;
}
