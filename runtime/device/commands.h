// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_DEVICE_COMMANDS_H
#define EPIC_DEVICE_COMMANDS_H

#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>

#include "epic_rt.h"
#include "controller.h"

typedef struct ProgramInstance ProgramInstance;

enum {
    NVME_SUCCESS        = 0x0000,
    NVME_INVALID_OPCODE = 0x0001,
    NVME_INVALID_FIELD  = 0x0002,
    NVME_DNR            = 0x4000,
};

struct NvmeRequest {
    NvmeCmd cmd;
    EpicDeviceCompletion completion;
    TAILQ_ENTRY(NvmeRequest) csd_entry;
};

uint16_t copy_host(const NvmeCmd* cmd, void* data, uint32_t len, bool to_host);

void epic_init_objects(Controller* n);

void epic_init_programs(Controller* n);


uint16_t epic_write_object(Controller* n, NvmeRequest* req);
uint16_t epic_read_object(Controller* n, NvmeRequest* req);
uint16_t epic_release_object(Controller* n, NvmeCmd* cmd);
uint16_t epic_load_program(Controller* n, NvmeRequest* req);
uint16_t epic_call_stats(Controller* n, NvmeCmd* cmd);
bool epic_exec_program(Controller* n, NvmeRequest* req);

void report_call_end(const ProgramInstance* pi, const char* format, va_list args);

void push_cpl_req(Controller* n, NvmeRequest* req);
NvmeRequest* poll_csd_completion(Controller* n);

static inline bool range_within(uint64_t total, uint64_t offset, uint64_t len) {
    return offset <= total && len <= total - offset;
}

static inline bool piece_follows(uint64_t total, uint64_t received, uint64_t offset, uint64_t len) {
    return offset == received && range_within(total, offset, len);
}

__attribute__((format(printf, 1, 2))) uint16_t epic_refuse_cmd(const char* format, ...);

#endif
