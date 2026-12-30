// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#define _GNU_SOURCE
#include <err.h>
#include <string.h>
#include <sys/mman.h>

#include "controller.h"
#include "epic_die.h"
#include "scheduler.h"
#include "host/host.h"
#include "commands.h"
#include "device_memory.h"

static Controller ctrl = { .flash = { .fd = -1, .size = 4ll << 30 } };
static GMutex lock;
static GCond work, completed;
static bool requested;
static SpanPool free_pages;

static void init_flash(void) {
    int flags = MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE;
    ctrl.flash.data = mmap(NULL, ctrl.flash.size, PROT_READ | PROT_WRITE, flags, -1, 0);
    if (ctrl.flash.data == MAP_FAILED)
        err(1, "%ld bytes of flash", ctrl.flash.size);
}

static void deliver(EpicDeviceCompletion cpl) {
    EpicCsdCompletion* done = cpl.tag;
    done->res64 = cpl.status ? EPIC_CSD_FAILED : cpl.result;
    done->completed = true;
}

// Fibers belong to one thread. Advance only on demand so all submissions
// preceding a wait can participate in the same seeded schedule.
static void* drive(void* seed) {
    RtContext* ctx = init_runtime_context(&ctrl, 0, seed);
    g_mutex_lock(&lock);
    for (;;) {
        while (!requested)
            g_cond_wait(&work, &lock);
        requested = false;
        EpicDeviceCompletion cpl;
        EpicDeviceState state;
        do {
            state = poll_device(&ctrl, ctx, &cpl);
        } while (state == EPIC_DEVICE_RUNNING);
        if (state == EPIC_DEVICE_IDLE)
            epic_die("no pending command for completion");
        deliver(cpl);
        g_cond_broadcast(&completed);
    }
    return NULL;
}

int epic_host_csd_fd(void) {
    static gsize initialized;
    if (g_once_init_enter(&initialized)) {
        const char* timed = getenv("EPIC_HOST_TIMED");
        const char* path = getenv("EPIC_HOST_RESOURCES");
        char* error = load_resources(&ctrl, path, timed && !strcmp(timed, "1"));
        if (error)
            errx(2, "%s", error);
        configure_device(&ctrl);
        if (!ctrl.flash.data)
            init_flash();
        init_spans(&free_pages, ctrl.flash.size / FLASH_PAGE_BYTES);
        start_device(&ctrl);
        if (!ctrl.timed) {
            static guint64 seed;
            const char* text = getenv("EPIC_HOST_FIBER_SEED");
            if (text && !g_ascii_string_to_unsigned(text, 10, 0, G_MAXUINT64, &seed, NULL))
                epic_die("EPIC_HOST_FIBER_SEED is '%s', not an unsigned decimal integer", text);
            g_thread_unref(g_thread_new("epic-device", drive, text ? &seed : NULL));
        }
        g_once_init_leave(&initialized, 1);
    }
    return 0;
}

uint32_t epic_csd_max_transfer(void) {
    return EPIC_SIM_MAX_TRANSFER;
}

uint16_t copy_host(const NvmeCmd* cmd, void* data, uint32_t len, bool to_host) {
    if (len > cmd->ubuf_len || cmd->ubuf_len > epic_csd_max_transfer() || (len && !cmd->ubuf))
        return epic_refuse_cmd("cannot copy %u bytes with a host buffer of %u", len, cmd->ubuf_len);
    if (len) {
        void* host = (void*)(uintptr_t)cmd->ubuf;
        memcpy(to_host ? host : data, to_host ? data : host, len);
    }
    return NVME_SUCCESS;
}

int submit_command(int fd, const NvmeCmd* cmd, EpicCsdCompletion* done) {
    (void)fd;
    epic_host_csd_fd();
    g_autoptr(GMutexLocker) guard = g_mutex_locker_new(&lock);
    *done = (EpicCsdCompletion){0};
    submit_device(&ctrl, cmd, done);
    return 0;
}

int epic_csd_wait(EpicCsdCompletion* done) {
    g_autoptr(GMutexLocker) guard = g_mutex_locker_new(&lock);
    while (!done->completed) {
        if (!ctrl.timed && ctrl.running_calls) {
            requested = true;
            g_cond_signal(&work);
            g_cond_wait(&completed, &lock);
            continue;
        }
        EpicDeviceCompletion cpl;
        switch (poll_device(&ctrl, NULL, &cpl)) {
            case EPIC_DEVICE_COMPLETED: deliver(cpl); break;
            case EPIC_DEVICE_RUNNING: __builtin_ia32_pause(); break;
            case EPIC_DEVICE_IDLE: epic_die("no pending command for completion");
        }
    }
    return (int)done->res64;
}

size_t epic_host_flash_bytes(void) {
    return span_end(&free_pages, ctrl.flash.size / FLASH_PAGE_BYTES) * FLASH_PAGE_BYTES;
}

static uint64_t snapshot(const void* image, uint64_t size) {
    int fd = epic_host_csd_fd();
    size_t pages = FLASH_PAGES(size);
    size_t start = pages ? take_span(&free_pages, pages, 1, 0) : 0;
    if (start == SIZE_MAX)
        return 0;
    if (size) {
        char* dst = (char*)ctrl.flash.data + start * FLASH_PAGE_BYTES;
        memcpy(dst, image, size);
        memset(dst + size, 0, pages * FLASH_PAGE_BYTES - size);
    }
    SrEntryDesc extent = { .snsid = 1, .slba = start * FLASH_PAGE_BLOCKS,
        .rpars.nlb = pages * FLASH_PAGE_BLOCKS };
    uint64_t key = register_file_extents(fd, &extent, 1, size);
    if (!key) {
        give_span(&free_pages, start, pages);
        return 0;
    }
    CsdObj* file = acquire_object(ctrl.file_table, key, false);
    file->owned_pages = &free_pages;
    release_object(file, false);
    return key;
}

uint64_t epic_host_flash_array(const void* data, epic_bytes_t bytes) {
    uint64_t key = bytes < 0 ? 0 : snapshot(data, bytes);
    if (!key)
        epic_die("cannot register a flash array of %ld bytes", bytes);
    return key;
}

uint64_t register_file_fd(int nvme_fd, int fd, const char* path, const struct stat* st) {
    (void)nvme_fd;
    uint64_t size = st->st_size;
    void* image = map_file(fd, size, path);
    if (image == MAP_FAILED)
        return 0;
    uint64_t key = snapshot(image, size);
    if (image)
        munmap(image, size);
    return key;
}
