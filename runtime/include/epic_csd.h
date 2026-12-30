// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_CSD_H
#define EPIC_CSD_H

#include <stdbool.h>
#include <stdint.h>

#include "epic_cmdset.h"
#include "epic_rt.h"

/// Initialize the calling thread and return the device descriptor.
int epic_host_csd_fd(void);

/// Load a program and return its device-assigned index, or -1 on failure.
int epic_csd_load(int fd, const char *path);
int epic_csd_unload(int fd, uint16_t pind);
int epic_csd_read_stats(int nvme_fd, ProgCallStats* stats);

/// A failed command sets res64 to EPIC_CSD_FAILED.
typedef struct {
  uint64_t res64;
  bool completed;
} EpicCsdCompletion;

#define EPIC_CSD_FAILED UINT64_MAX

// Accepted calls consume host inputs even if execution fails.
static inline bool epic_csd_accepted(const EpicCsdCompletion* done) {
    return done->completed && done->res64 != EPIC_CSD_FAILED && done->res64 != EPIC_CALL_BAD_BINDING;
}

/// Use this for every wait on this thread. It can reap another caller's completion.
int epic_csd_wait(EpicCsdCompletion *done);

/// Keep done and the sector-aligned buffer valid until completion. Size the
/// buffer with exec_buffer_bytes(num_params, data_bytes). Returns -1 on failure.
int epic_csd_submit_exec(int nvme_fd, uint16_t pind, EpicCsdCompletion* done, const uint64_t* params,
                         uint32_t num_params, const void* data, uint32_t data_bytes, uint64_t* buffer);

typedef struct {
  const char *path;
  uint64_t key, bytes;
} EpicCsdFile;

/// Bind once per file. Keep the file unchanged until all users finish and release it by path or key.
uint64_t epic_csd_bind_file(int fd, const char* path, uint64_t* bytes);
int epic_csd_unbind_file(int fd, const char* path);
int epic_csd_release_file(int fd, uint64_t key);

/// Allocate in EPIC_MEMORY_SLM or a unit's local memory. Returns zero on failure.
uint64_t epic_csd_upload(int fd, int32_t space, const void* buf, uint64_t len);
/// Create an SLM object under a caller-supplied key. Returns zero on success.
int epic_csd_write(int fd, uint64_t key, const void* buf, uint64_t len);
int epic_csd_release(int fd, uint64_t key);

/// Copies up to len bytes. Returns the full object size or -1 on failure.
int64_t epic_csd_read(int fd, uint64_t key, void *buf, uint64_t len);

/// Returns a new key for a host object or a result.
uint64_t epic_csd_new_key(void);

#endif
