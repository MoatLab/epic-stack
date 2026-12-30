// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_CMDSET_H
#define EPIC_CMDSET_H
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>

#define SECTOR_SIZE 512
#define FLASH_PAGE_BYTES 4096
#define FLASH_PAGE_BLOCKS (FLASH_PAGE_BYTES / SECTOR_SIZE)
#define FLASH_PAGES(bytes) (((bytes) + FLASH_PAGE_BYTES - 1) / FLASH_PAGE_BYTES)

typedef enum {
    Object_Write_Opcode     = 0xa1,
    Object_Read_Opcode      = 0xa2,
    File_Bind_Opcode        = 0xa3,
    Object_Release_Opcode   = 0xa4,
    Object_Upload_Opcode    = 0xa5,
    Prog_Load_Opcode        = 0xb1,
    Prog_Execute_Opcode     = 0xb3,
    Prog_Stats_Opcode       = 0xb4,
} CsdOpcode;

// Write supplies a host key. Upload and file binding allocate device keys.
#define EPIC_DEVICE_KEY_BASE (1ull << 63)

// slba and rpars.nlb count sectors. Unlike NVMe, rpars.nlb uses all 32 bits.
typedef struct {
    uint32_t snsid;
    uint32_t rsvd1;
    uint64_t slba;
    struct {
        uint32_t nlb;
    } rpars;
    uint32_t rsvd[5];
} SrEntryDesc;

// CDW 10–15 depend on the opcode. The first piece returns the object key
// or program index for subsequent pieces.
typedef struct {
    uint64_t key;
    uint32_t len;
    union {
        int32_t space;
        uint32_t num_extents;
    };
    uint64_t offset;
} ObjectTransfer;

typedef struct {
    uint16_t pind;
    uint8_t reserved8;
    uint8_t unload : 1, reserved : 7;
    uint32_t psize;
    uint64_t reserved64;
    uint32_t numb, loff;
} ProgLoad;

// Inline data takes precedence over parameters. Larger data follows the
// parameters in ubuf. With no data, the first parameters occupy param.
typedef struct {
    uint64_t param[2];
    uint32_t param_num, data_size;
} ProgExec;

typedef struct NvmeCmd {
    uint8_t opcode, flags;
    uint16_t cid;
    uint32_t nsid;
    union {
        uint64_t total;  // Object or file size.
        uint16_t pind;   // Execute only.
    };
    uint64_t metadata, ubuf;
    uint32_t metadata_len, ubuf_len;
    union {
        ObjectTransfer transfer;
        struct { uint64_t key; uint32_t file; } release;
        ProgLoad load;
        ProgExec exec;
    };
} NvmeCmd;

static_assert(sizeof(NvmeCmd) == 64 && offsetof(NvmeCmd, ubuf) == 24 &&
              offsetof(NvmeCmd, exec) == 40, "NVMe command layout");

// Reading these counters resets them.
typedef struct {
    int64_t     flash_reads;
    int64_t     flash_bytes;
    int64_t     ppn_translates;
    int64_t     ppn_translate_bytes;
    int64_t     ppn_partitions;
    int64_t     ppn_senses;
    int64_t     ppn_reads;
    int64_t     ppn_read_bytes;
    int64_t     dma_starts;
    int64_t     dma_bytes;
    int64_t     dma_waits;
    int64_t     kernel_dispatches;
    int64_t     lock_waits;
    int64_t     open_waits;
    int64_t     host_transfers;
    int64_t     host_transfer_bytes;
} ProgCallStats;

#define EXEC_CMD_PARAM_BYTES sizeof(((ProgExec*)0)->param)

static inline bool exec_data_in_cmd(uint32_t data_bytes) { return data_bytes <= EXEC_CMD_PARAM_BYTES; }

static inline uint32_t exec_params_in_cmd(uint32_t num_params, uint32_t data_bytes) {
    uint32_t words = EXEC_CMD_PARAM_BYTES / sizeof(uint64_t);
    if (data_bytes)
        return 0;
    return num_params < words ? num_params : words;
}

static inline uint32_t exec_buffer_bytes(uint32_t num_params, uint32_t data_bytes) {
    uint32_t params_bytes = (num_params - exec_params_in_cmd(num_params, data_bytes)) * sizeof(uint64_t);
    return params_bytes + (exec_data_in_cmd(data_bytes) ? 0 : data_bytes);
}

#define EPIC_CSD_MIN_TRANSFER 4096
static_assert(sizeof(ProgCallStats) <= EPIC_CSD_MIN_TRANSFER, "ProgCallStats is one transfer");

#endif
