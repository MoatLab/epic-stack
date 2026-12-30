// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include <riscv_vector.h>
#include <stddef.h>
#include <stdint.h>

#include "epic_kernel_abi.h"
#include "epic_timing.h"
#include "epic_nfp_regs.h"

#ifndef EPIC_NFP_PAGE_BYTES
#error "EPIC_NFP_PAGE_BYTES: the model's flash.page_bytes"
#endif
#ifndef EPIC_NFP_DIES
#error "EPIC_NFP_DIES: the dies of a channel, the model's flash.chips_per_channel"
#endif

#define REG(base, offset) (*(volatile uint64_t *)(uintptr_t)((base) + (offset)))

/* Orders the kernel's accesses to nfp_local against a device's: before the command
   that starts it, and after the poll that saw it done. */
#define FENCE() __asm__ volatile("fence iorw, iorw" ::: "memory")

/* The compiler's <workload>_nfp_kernels.c. */
extern const EpicKernelFunc epic_nfp_kernel_entries[];
extern const int64_t epic_nfp_kernel_count;

extern uint8_t _local_start[], _stack_top[];

/* The local copy of the argument record; LAUNCH_ARGS_BYTES may not exceed it. */
static uint64_t record[512];

/* Of each die of the channel. */
static EpicSenseQueue senses[EPIC_NFP_DIES];

static void console(const char *text) {
  while (*text)
    REG(EPIC_WORKER_CTL_BASE, EPIC_WORKER_CONSOLE) = (uint8_t)*text++;
}

static void console_hex(uint64_t value) {
  char text[19] = "0x";
  for (int i = 0; i < 16; i++)
    text[2 + i] = "0123456789abcdef"[(value >> (60 - 4 * i)) & 15];
  text[18] = 0;
  console(text);
}

/* Ends the worker on a failed assertion; condition -1 marks a fault of the runtime itself. */
static void __attribute__((noreturn)) stop(int64_t condition, int64_t value) {
  REG(EPIC_WORKER_CTL_BASE, EPIC_WORKER_ASSERT_CONDITION) = (uint64_t)condition;
  REG(EPIC_WORKER_CTL_BASE, EPIC_WORKER_ASSERT_VALUE) = (uint64_t)value;
  REG(EPIC_WORKER_CTL_BASE, EPIC_WORKER_STATUS) = EPIC_STATUS_ASSERT_FAILED;
  for (;;) {
  }
}

static void __attribute__((noreturn)) fault(const char *what, uint64_t value) {
  console("nfp runtime: ");
  console(what);
  console(" ");
  console_hex(value);
  console("\n");
  stop(-1, (int64_t)value);
}

void epic_worker_trap(uint64_t cause, uint64_t pc, uint64_t value) {
  console("nfp trap: mcause ");
  console_hex(cause);
  console(" mepc ");
  console_hex(pc);
  console(" mtval ");
  console_hex(value);
  console("\n");
  stop(-1, (int64_t)cause);
}

static int is_local(intptr_t address) {
  return address >= (intptr_t)_local_start && address < (intptr_t)_stack_top;
}

/* The die of the page PPA holds. */
static EpicSenseQueue *die_queue(void) {
  return &senses[REG(EPIC_FLASH_BASE, EPIC_FLASH_DIE)];
}

static void send_senses(EpicSenseQueue *queue) {
  uint64_t ppa;
  while (epic_next_sense(queue, EPIC_FLASH_DIE_PAGES, &ppa)) {
    REG(EPIC_FLASH_BASE, EPIC_FLASH_PPA) = ppa;
    REG(EPIC_FLASH_BASE, EPIC_FLASH_CMD) = EPIC_FLASH_CMD_SENSE;
  }
}

void epic_ppn_sense(intptr_t instance, const epic_ppa_t *phys, intptr_t entries,
                    intptr_t start, intptr_t bytes) {
  (void)instance;
  const int64_t page = EPIC_NFP_PAGE_BYTES;
  if (bytes <= 0)
    return;
  for (int64_t entry = start / page; entry <= (start + bytes - 1) / page;
       entry++) {
    if (entry >= entries)
      fault("epic_ppn_sense past its address window; entry", (uint64_t)entry);
    REG(EPIC_FLASH_BASE, EPIC_FLASH_PPA) = (uint64_t)phys[entry];
    EpicSenseQueue *queue = die_queue();
    if (!epic_queue_sense(queue, (uint64_t)phys[entry]))
      fault("epic_ppn_sense past the unread senses a die keeps; PPA",
            (uint64_t)phys[entry]);
    send_senses(queue);
  }
}

/* The token is the flash ISSUED count after the last transfer, 0 for none. */
intptr_t epic_ppn_read(intptr_t instance, const epic_ppa_t *phys,
                       intptr_t entries, intptr_t start, intptr_t bytes,
                       intptr_t destination) {
  (void)instance;
  const int64_t page = EPIC_NFP_PAGE_BYTES;
  FENCE();
  if (!is_local(destination) || !is_local(destination + bytes - 1))
    fault("epic_ppn_read into memory outside nfp_local; destination",
          (uint64_t)destination);
  for (int64_t at = start; at < start + bytes;) {
    int64_t entry = at / page, within = at % page;
    int64_t run = page - within < start + bytes - at ? page - within
                                                     : start + bytes - at;
    if (entry >= entries)
      fault("epic_ppn_read past its address window; entry", (uint64_t)entry);
    REG(EPIC_FLASH_BASE, EPIC_FLASH_PPA) = (uint64_t)phys[entry];
    REG(EPIC_FLASH_BASE, EPIC_FLASH_PAGE_OFFSET) = (uint64_t)within;
    REG(EPIC_FLASH_BASE, EPIC_FLASH_BYTES) = (uint64_t)run;
    REG(EPIC_FLASH_BASE, EPIC_FLASH_LOCAL_ADDR) =
        (uint64_t)(destination + (at - start));
    REG(EPIC_FLASH_BASE, EPIC_FLASH_CMD) = EPIC_FLASH_CMD_TRANSFER;
    EpicSenseQueue *queue = die_queue();
    epic_dequeue_page(queue, (uint64_t)phys[entry], EPIC_FLASH_DIE_PAGES);
    send_senses(queue);
    at += run;
  }
  return bytes > 0 ? (intptr_t)REG(EPIC_FLASH_BASE, EPIC_FLASH_ISSUED) : 0;
}

void epic_ppn_wait(intptr_t instance, intptr_t token) {
  (void)instance;
  if (token == 0)
    return;
  REG(EPIC_FLASH_BASE, EPIC_FLASH_AWAIT) = (uint64_t)token;
  while (REG(EPIC_FLASH_BASE, EPIC_FLASH_DONE) < (uint64_t)token) {
  }
  FENCE();
}

/* The token is the DMA ISSUED count after the DMA, 0 for none. */
intptr_t epic_dma_start(intptr_t instance, int32_t unit_id, int32_t direction,
                        intptr_t source, intptr_t destination, intptr_t bytes) {
  (void)instance;
  if (unit_id != EPIC_UNIT_NFP)
    fault("epic_dma_start on another unit; unit", (uint64_t)unit_id);
  if (bytes <= 0)
    return 0;
  int inbound = direction == EPIC_DMA_SLM_TO_LOCAL;
  if (is_local(destination) != inbound || is_local(source) == inbound)
    fault("epic_dma_start direction disagrees with endpoints; source",
          (uint64_t)source);
  while (REG(EPIC_SLM_DMA_BASE, EPIC_DMA_FREE) == 0) {
  }
  FENCE();
  REG(EPIC_SLM_DMA_BASE, EPIC_DMA_SLM_ADDR) =
      (uint64_t)(inbound ? source : destination);
  REG(EPIC_SLM_DMA_BASE, EPIC_DMA_LOCAL_ADDR) =
      (uint64_t)(inbound ? destination : source);
  REG(EPIC_SLM_DMA_BASE, EPIC_DMA_BYTES) = (uint64_t)bytes;
  REG(EPIC_SLM_DMA_BASE, EPIC_DMA_CTRL) = direction;
  return (intptr_t)REG(EPIC_SLM_DMA_BASE, EPIC_DMA_ISSUED);
}

/* DMAs complete in issue order. */
void epic_dma_wait(intptr_t instance, intptr_t token) {
  (void)instance;
  if (token == 0)
    return;
  REG(EPIC_SLM_DMA_BASE, EPIC_DMA_AWAIT) = (uint64_t)token; /* starts a wait_dma event */
  while (REG(EPIC_SLM_DMA_BASE, EPIC_DMA_DONE) < (uint64_t)token) {
  }
  FENCE();
}

/* `condition` is the text of the check, in the worker's image. */
void epic_assert_fail(intptr_t instance, void *condition, intptr_t value) {
  (void)instance;
  console("nfp assertion failed: ");
  console(condition);
  console("\n");
  stop((intptr_t)condition, value);
}

void epic_worker_start(void) {
  REG(EPIC_WORKER_CTL_BASE, EPIC_WORKER_STATUS) = EPIC_STATUS_RUNNING;
  uint64_t kernel = REG(EPIC_WORKER_CTL_BASE, EPIC_WORKER_LAUNCH_KERNEL);
  intptr_t worker = (intptr_t)REG(EPIC_WORKER_CTL_BASE, EPIC_WORKER_LAUNCH_WORKER);
  intptr_t args = (intptr_t)REG(EPIC_WORKER_CTL_BASE, EPIC_WORKER_LAUNCH_ARGS);
  intptr_t args_bytes =
      (intptr_t)REG(EPIC_WORKER_CTL_BASE, EPIC_WORKER_LAUNCH_ARGS_BYTES);
  if (kernel >= (uint64_t)epic_nfp_kernel_count)
    fault("LAUNCH_KERNEL names no entry of this image", kernel);
  if (args_bytes > (intptr_t)sizeof record)
    fault("the argument record exceeds the runtime's copy; bytes",
          (uint64_t)args_bytes);
  for (int die = 0; die < EPIC_NFP_DIES; die++)
    senses[die].num = senses[die].num_sent = 0;
  epic_dma_wait(0, epic_dma_start(0, EPIC_UNIT_NFP, EPIC_DMA_SLM_TO_LOCAL,
                                        args, (intptr_t)record, args_bytes));
  epic_nfp_kernel_entries[kernel](0, worker, record);
  REG(EPIC_WORKER_CTL_BASE, EPIC_WORKER_STATUS) = EPIC_STATUS_DONE;
}
