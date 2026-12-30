// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_RUNTIME_EPIC_TIMING_H
#define EPIC_RUNTIME_EPIC_TIMING_H

#include <stdbool.h>
#include <stdint.h>

#include "epic_types.h"

typedef enum EpicResourceKind {
#define EPIC_RESOURCE(CONSTANT, name) EPIC_RESOURCE_##CONSTANT,
#include "epic_resources.def"
  EPIC_NUM_RESOURCE_KINDS
} EpicResourceKind;

// Bump when timing rules change. epic-gem5 requires a matching version.
#define EPIC_TIMING_VERSION 2

static inline uint32_t epic_flash_channel(uint64_t page, uint32_t channels) {
    return page % channels;
}

static inline uint32_t epic_flash_die(uint64_t page, uint32_t channels, uint32_t dies) {
    return page / channels % dies;
}

#define EPIC_FLASH_DIE_PAGES 2

#define EPIC_DMA_DESCRIPTORS 16

typedef struct EpicResource {
  int32_t kind;
#define EPIC_RESOURCE_FIELD(type, name) type name;
#include "epic_resources.def"
} EpicResource;

#define EPIC_SENSE_QUEUE_PAGES 32
typedef struct EpicSenseQueue {
  uint32_t num, num_sent;
  uint64_t pages[EPIC_SENSE_QUEUE_PAGES];
} EpicSenseQueue;

static inline bool epic_queue_sense(EpicSenseQueue *queue, uint64_t page) {
  if (queue->num == EPIC_SENSE_QUEUE_PAGES)
    return false;
  queue->pages[queue->num++] = page;
  return true;
}

static inline bool epic_next_sense(EpicSenseQueue* queue, uint32_t die_pages, uint64_t* page) {
    bool second_sense_waits = queue->num_sent && queue->pages[0] == queue->pages[1];
    if (queue->num_sent >= queue->num || queue->num_sent >= die_pages || second_sense_waits)
        return false;
    *page = queue->pages[queue->num_sent++];
    return true;
}

static inline void epic_dequeue_page(EpicSenseQueue* queue, uint64_t page, uint32_t die_pages) {
    uint32_t at = 0, num = 0;
    while (at < queue->num && queue->pages[at] != page)
        at++;
    bool sent = at < queue->num_sent;
    bool displaced = !sent && queue->num_sent == die_pages;
    uint32_t dropped = displaced ? die_pages : 0;
    queue->num_sent -= sent ? 1 : dropped;
    for (uint32_t i = dropped; i < queue->num; i++)
        if (i != at)
            queue->pages[num++] = queue->pages[i];
    queue->num = num;
}

static inline int32_t epic_engine_descriptors(const EpicResource *engine) {
  return engine->servers + engine->queue;
}

#ifdef EPIC_TIME_T
typedef EPIC_TIME_T epic_time_t;

static inline epic_time_t epic_max_time(epic_time_t a, epic_time_t b) {
  return a > b ? a : b;
}

static inline double epic_page_bus_time(const EpicResource *bus, double bytes) {
  return bus->fixed + bytes / bus->rate;
}

static inline epic_time_t epic_dma_begin(epic_time_t core_time,
                                         epic_time_t engine_free,
                                         const EpicResource *engine) {
  return epic_max_time(core_time, engine_free) + (epic_time_t)engine->fixed;
}

static inline epic_time_t epic_dma_end(epic_time_t begin, double bytes,
                                       epic_time_t slm_end,
                                       const EpicResource *local) {
  return epic_max_time(slm_end, begin + (epic_time_t)(bytes / local->rate));
}

static inline epic_time_t epic_read_end(epic_time_t bus_begin, double bytes,
                                        const EpicResource *bus,
                                        const EpicResource *local) {
  double bus_time = epic_page_bus_time(bus, bytes);
  double local_time = bytes / local->rate;
  return bus_begin + epic_max_time((epic_time_t)bus_time, (epic_time_t)local_time);
}

static inline epic_time_t epic_serve(epic_time_t *free_at, epic_time_t ready,
                                     epic_time_t duration) {
  epic_time_t begin = epic_max_time(ready, *free_at);
  *free_at = begin + duration;
  return begin;
}

typedef struct EpicFlashPage {
  bool valid;
  uint64_t page;
  epic_time_t ready;
} EpicFlashPage;

typedef struct EpicFlashDie {
  epic_time_t free_at;
  EpicFlashPage sensing;
  EpicFlashPage sensed;
} EpicFlashDie;

static inline bool epic_flash_die_holds(const EpicFlashPage* held, uint64_t page) {
    return held->valid && held->page == page;
}

static inline void epic_flash_die_settle(EpicFlashDie *die, epic_time_t now) {
  if (die->sensing.valid && die->sensing.ready <= now && !die->sensed.valid) {
    die->sensed = die->sensing;
    die->sensing.valid = false;
  }
}

static inline void epic_flash_die_sense(EpicFlashDie *die, uint64_t page,
                                        epic_time_t read_latency,
                                        epic_time_t time) {
  epic_flash_die_settle(die, time);
  if (epic_flash_die_holds(&die->sensed, page) ||
      epic_flash_die_holds(&die->sensing, page) ||
      (die->sensing.valid && die->sensed.valid))
    return;
  if (die->sensing.valid)
    die->sensed = die->sensing;
  die->free_at = epic_max_time(time, die->free_at) + read_latency;
  die->sensing.valid = true;
  die->sensing.page = page;
  die->sensing.ready = die->free_at;
}

static inline epic_time_t epic_flash_die_take(EpicFlashDie *die, uint64_t page,
                                              epic_time_t read_latency,
                                              epic_time_t time) {
  epic_flash_die_sense(die, page, read_latency, time);
  epic_time_t ready;
  if (epic_flash_die_holds(&die->sensed, page)) {
    ready = die->sensed.ready;
    die->sensed.valid = false;
  } else if (epic_flash_die_holds(&die->sensing, page)) {
    ready = die->sensing.ready;
    die->sensing.valid = false;
  } else {
    ready = epic_max_time(time, die->free_at) + read_latency;
    die->free_at = ready;
    die->sensing.valid = die->sensed.valid = false;
  }
  return ready;
}
#endif

#endif
