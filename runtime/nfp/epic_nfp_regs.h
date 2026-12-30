// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

/* Shared 64-bit MMIO registers for the NFP runtime and gem5. */
#ifndef EPIC_NFP_REGS_H
#define EPIC_NFP_REGS_H

#include "epic_types.h"

#define EPIC_REGS_BASE 0x10000000ull
#define EPIC_REGS_BLOCK 0x1000ull

#define EPIC_WORKER_CTL_BASE (EPIC_REGS_BASE + 0x0000ull)
#define EPIC_SLM_DMA_BASE (EPIC_REGS_BASE + 0x1000ull)
#define EPIC_FLASH_BASE (EPIC_REGS_BASE + 0x2000ull)

/* EpicWorkerCtl. */
#define EPIC_WORKER_LAUNCH_KERNEL 0x00   /* read: index into the image's entry table */
#define EPIC_WORKER_LAUNCH_WORKER 0x08     /* read */
#define EPIC_WORKER_LAUNCH_ARGS 0x10     /* read: address of the argument record */
#define EPIC_WORKER_LAUNCH_ARGS_BYTES 0x18
#define EPIC_WORKER_STATUS 0x28          /* write: EPIC_STATUS_* */
#define EPIC_WORKER_ASSERT_CONDITION 0x30
#define EPIC_WORKER_ASSERT_VALUE 0x38
#define EPIC_WORKER_CONSOLE 0x40         /* write: one character; simulation only */

#define EPIC_STATUS_RUNNING 1
#define EPIC_STATUS_DONE 2
#define EPIC_STATUS_ASSERT_FAILED 3

/* EpicSlmDma. */
#define EPIC_DMA_SLM_ADDR 0x00   /* write: SLM end, a byte address */
#define EPIC_DMA_LOCAL_ADDR 0x08 /* write: nfp_local end */
#define EPIC_DMA_BYTES 0x10      /* write: length */
#define EPIC_DMA_CTRL 0x18       /* write: EPIC_DMA_*; issues and latches */
#define EPIC_DMA_ISSUED 0x20     /* read: DMAs issued */
#define EPIC_DMA_DONE 0x28       /* read: DMAs complete; they complete in issue order */
#define EPIC_DMA_FREE 0x30       /* read: free descriptors; CTRL with none free is an error */
#define EPIC_DMA_AWAIT 0x38      /* write: the ISSUED count of the DMA the DONE polls after it
                                    wait for; worker-events.csv records it */

/* EpicFlashChannel. */
#define EPIC_FLASH_PPA 0x00         /* write: physical page address, a byte address */
#define EPIC_FLASH_PAGE_OFFSET 0x08 /* write: first byte within the page */
#define EPIC_FLASH_BYTES 0x10       /* write: length; a transfer stays inside one page */
#define EPIC_FLASH_LOCAL_ADDR 0x18  /* write: nfp_local address the data lands at */
#define EPIC_FLASH_CMD 0x20         /* write: EPIC_FLASH_CMD_*; issues and latches */
#define EPIC_FLASH_ISSUED 0x28      /* read: transfers issued */
#define EPIC_FLASH_DONE 0x30        /* read: transfers complete; they complete in issue order */
#define EPIC_FLASH_DIE 0x38         /* read: the die of the page PPA names; stands for the die
                                       bits of a PPA */

#define EPIC_FLASH_AWAIT 0x40       /* write: transfer token for the following DONE polls */

#define EPIC_FLASH_CMD_SENSE 1
#define EPIC_FLASH_CMD_TRANSFER 2

#endif
