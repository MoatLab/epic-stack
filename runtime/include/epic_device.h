// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_DEVICE_H
#define EPIC_DEVICE_H

#include <stdbool.h>
#include <stdint.h>

// The device runtime inside an SSD emulator. Load libepic_device.so with RTLD_GLOBAL,
// since programs bind to its runtime entries, and look up `epic_device`. A process holds
// one device.

#define EPIC_DEVICE_VERSION 6

typedef enum { EPIC_NAND_READ, EPIC_NAND_PROGRAM, EPIC_NAND_ERASE } EpicNandOp;

typedef struct EpicNandGeometry {
    int channels, dies_per_channel, page_bytes;
} EpicNandGeometry;

typedef struct EpicDeviceConfig {
    // The bytes of the namespace that holds the files, at their logical addresses.
    void* flash;
    int flash_fd; // Borrowed backing descriptor, or -1 for an anonymous namespace.
    int64_t flash_bytes;
    // Copies between buf and the start of the host buffer of the command being submitted.
    // Returns an NVMe status.
    uint16_t (*copy)(void* host, void* buf, uint32_t len, bool to_host);
    void* host;
} EpicDeviceConfig;

typedef struct EpicDeviceCompletion {
    void* tag;
    uint16_t status;
    uint64_t result;
} EpicDeviceCompletion;

typedef enum EpicDeviceState {
    EPIC_DEVICE_IDLE,
    EPIC_DEVICE_RUNNING,
    EPIC_DEVICE_COMPLETED,
} EpicDeviceState;

typedef struct EpicDeviceOps {
    int32_t version;
    // Before creating the namespace, load the table and get its geometry.
    // Release any returned error with g_free.
    char* (*load_resources)(const char* path, EpicNandGeometry* geometry);
    /// Call this once. A bad configuration prints a message and ends the process with
    /// exit() or abort(), so call it on a thread that may.
    void (*configure)(const EpicDeviceConfig* config);
    /// One device thread calls start once and then handles submit and poll.
    void (*start)(void);
    // FTL thread. Absolute times use CLOCK_MONOTONIC. Durations are in nanoseconds.
    uint64_t (*nand)(EpicNandOp op, int channel, int die, uint64_t start_ns, uint64_t duration_ns,
                     uint64_t* channel_free, uint64_t* die_free);
    /// Takes a 64-byte submission queue entry. Host memory is accessed only here.
    void (*submit)(const void* command, void* tag);
    /// Runs device work. Fills completion when it returns EPIC_DEVICE_COMPLETED.
    EpicDeviceState (*poll)(EpicDeviceCompletion* completion);
} EpicDeviceOps;

extern const EpicDeviceOps epic_device;

#endif
