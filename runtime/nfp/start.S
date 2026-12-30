// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

/* Reset entry of the NFP worker image: stack, FP and vector state, trap vector,
   then epic_worker_start, which ends by writing STATUS. */
    .section .text.start
    .globl _start
_start:
    la sp, _stack_top
    li t0, 0x6600          /* mstatus.FS and mstatus.VS: dirty */
    csrs mstatus, t0
    la t0, epic_worker_trap_entry
    csrw mtvec, t0
    call epic_worker_start
1:  j 1b

    .align 2
epic_worker_trap_entry:
    la sp, _stack_top
    csrr a0, mcause
    csrr a1, mepc
    csrr a2, mtval
    call epic_worker_trap
2:  j 2b
