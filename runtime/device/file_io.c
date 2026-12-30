// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include <stdlib.h>
#include <sys/mman.h>
#include <string.h>

#include "epic_die.h"
#include "controller.h"
#include "commands.h"
#include "file_io.h"
#include "device_memory.h"

static uint64_t extent_bytes(const SrEntryDesc* desc) { return (uint64_t)desc->rpars.nlb * SECTOR_SIZE; }

int set_file_offset(uint64_t capacity, CsdObj* file_obj) {
    const SrEntryDesc* sr_entries = (const SrEntryDesc*)file_obj->buf;
    uint64_t device_blocks = capacity / SECTOR_SIZE;
    uint64_t off = 0;

    file_obj->sr_offset = calloc(file_obj->nr, sizeof(uint64_t));
    if (!file_obj->sr_offset) {
        epic_refuse_cmd("cannot hold the offsets of %u extents", file_obj->nr);
        return -1;
    }
    for (uint32_t i = 0; i < file_obj->nr; i++) {
        uint64_t slba = sr_entries[i].slba;
        uint32_t nlb = sr_entries[i].rpars.nlb;
        if (slba % FLASH_PAGE_BLOCKS || nlb % FLASH_PAGE_BLOCKS) {
            epic_refuse_cmd("extent %u starts at block %lu and runs %u blocks; an extent is a whole "
                "number of %d-byte flash pages", i, slba, nlb, FLASH_PAGE_BYTES);
            return -1;
        }
        if (!range_within(device_blocks, slba, nlb)) {
            epic_refuse_cmd("extent %u names block %lu for %u blocks, and the device holds %lu",
                i, slba, nlb, device_blocks);
            return -1;
        }
        file_obj->sr_offset[i] = off;
        off += extent_bytes(&sr_entries[i]);
    }
    if (file_obj->file_size > off) {
        epic_refuse_cmd("a file of %lu bytes has extents holding %lu", file_obj->file_size, off);
        return -1;
    }
    return 0;
}

static int find_sr_index(const uint64_t* sr_offset, int nr, uint64_t offset) {
    int left = 0, right = nr - 1, result = 0;
    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (sr_offset[mid] <= offset) {
            result = mid;
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }
    return result;
}

uint64_t file_run(const CsdObj* file, uint64_t offset, uint64_t size, uint64_t* run, uint32_t* extent) {
    int index = find_sr_index(file->sr_offset, file->nr, offset);
    const SrEntryDesc* desc = (const SrEntryDesc*)file->buf + index;
    uint64_t offset_in_entry = offset - file->sr_offset[index];
    if (extent)
        *extent = file->first_extent + index;
    *run = MIN(size, extent_bytes(desc) - offset_in_entry);
    return desc->slba * SECTOR_SIZE + offset_in_entry;
}

void epic_read(Controller* n, const EpicFtlTask* task) {
    uint64_t run;
    for (uint64_t done = 0; done < task->size; done += run) {
        uint64_t start = file_run(task->file, task->offset + done, task->size - done, &run, NULL);
        uint8_t* dst = (uint8_t*)task->buf + done;
        if (flash_pages(dst)) {
            if (((uintptr_t)dst | start | run) % FLASH_PAGE_BYTES)
                epic_die("unaligned flash mapping");
            if (mmap(dst, run, PROT_READ, MAP_PRIVATE | MAP_FIXED | MAP_POPULATE,
                     n->flash.fd, start) == MAP_FAILED)
                epic_die("cannot map %lu flash bytes at offset %lu", run, start);
        } else {
            memcpy(dst, (uint8_t*)n->flash.data + start, run);
        }
    }
}
