// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include <string.h>
#include <sys/mman.h>

#include "scheduler.h"
#include "commands.h"
#include "epic_die.h"

void submit_device(Controller* n, const void* command, void* tag) {
    NvmeRequest* req = g_new0(NvmeRequest, 1);
    memcpy(&req->cmd, command, sizeof(req->cmd));
    req->completion.tag = tag;
    switch (req->cmd.opcode) {
        case Object_Write_Opcode:
        case Object_Upload_Opcode:
        case File_Bind_Opcode:
            req->completion.status = epic_write_object(n, req);
            break;
        case Object_Read_Opcode:
            req->completion.status = epic_read_object(n, req);
            break;
        case Object_Release_Opcode:
            req->completion.status = epic_release_object(n, &req->cmd);
            break;
        case Prog_Load_Opcode:
            req->completion.status = epic_load_program(n, req);
            break;
        case Prog_Execute_Opcode:
            if (epic_exec_program(n, req))
                return;
            break;
        case Prog_Stats_Opcode:
            req->completion.status = epic_call_stats(n, &req->cmd);
            break;
        default:
            epic_refuse_cmd("unknown opcode %#x", req->cmd.opcode);
            req->completion.status = NVME_INVALID_OPCODE | NVME_DNR;
    }
    push_cpl_req(n, req);
}

EpicDeviceState poll_device(Controller* n, RtContext* ctx, EpicDeviceCompletion* completion) {
    if (ctx && n->running_calls)
        rt_step(ctx);
    NvmeRequest* req = poll_csd_completion(n);
    if (!req)
        return n->running_calls ? EPIC_DEVICE_RUNNING : EPIC_DEVICE_IDLE;
    *completion = req->completion;
    g_free(req);
    return EPIC_DEVICE_COMPLETED;
}

// Bounded MPMC queue based on Dmitry Vyukov's algorithm.
typedef struct {
    _Atomic size_t turn;
    void* obj;
} RingSlot;

struct Ring {
    size_t size;
    _Alignas(64) _Atomic size_t head;
    _Alignas(64) _Atomic size_t tail;
    _Alignas(64) RingSlot slots[];
};

struct Ring* ring_create(size_t count) {
    size_t bytes = sizeof(struct Ring) + count * sizeof(RingSlot);
    struct Ring* ring = mmap(NULL, bytes, PROT_READ | PROT_WRITE,
        MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
    if (ring == MAP_FAILED)
        epic_die("cannot hold a ring of %zu entries", count);
    ring->size = count;
    return ring;
}

enum SlotState { SLOT_EMPTY, SLOT_FULL };

static RingSlot* claim_slot(struct Ring* ring, _Atomic size_t* end, enum SlotState state) {
    size_t at = *end;
    while (true) {
        RingSlot* slot = &ring->slots[at % ring->size];
        intptr_t ahead = slot->turn - (at - at % ring->size + state);
        if (ahead < 0)
            return NULL;
        if (ahead > 0)
            at = *end;
        else if (atomic_compare_exchange_weak(end, &at, at + 1))
            return slot;
    }
}

bool ring_push(struct Ring* ring, void* obj) {
    RingSlot* slot = claim_slot(ring, &ring->tail, SLOT_EMPTY);
    if (!slot)
        return false;
    slot->obj = obj;
    slot->turn++;
    return true;
}

void* ring_pop(struct Ring* ring) {
    RingSlot* slot = claim_slot(ring, &ring->head, SLOT_FULL);
    if (!slot)
        return NULL;
    void* obj = slot->obj;
    slot->turn += ring->size - 1;
    return obj;
}
