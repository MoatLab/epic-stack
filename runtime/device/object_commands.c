// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "controller.h"
#include "resources.h"
#include "epic_rt.h"
#include "device_memory.h"
#include "commands.h"
#include "file_io.h"

void epic_init_objects(Controller* n) {
    n->next_key = EPIC_DEVICE_KEY_BASE;
    n->slm_table = init_global_obj_table();
    n->file_table = init_global_obj_table();
}

static CsdObj* begin_upload(GlobalObjTable* table, uint64_t key, uint64_t bytes, int space) {
    CsdObj* obj = create_object(table, key, space, Obj_Uploading);
    if (!obj) {
        epic_refuse_cmd("host object %lu, whose handle already names an object", key);
        return NULL;
    }
    obj->buf_num_bytes = bytes;
    if (!alloc_content(obj)) {
        epic_refuse_cmd("cannot hold an object of %lu bytes in %s memory", bytes, memory_name(space));
        release_object(obj, true);
        return NULL;
    }
    return obj;
}

uint16_t epic_write_object(Controller* n, NvmeRequest* req) {
    const ObjectTransfer* part = &req->cmd.transfer;
    bool file = req->cmd.opcode == File_Bind_Opcode;
    GlobalObjTable* table = file ? n->file_table : n->slm_table;
    uint64_t bytes = file ? part->num_extents * sizeof(SrEntryDesc) : req->cmd.total;
    CsdObj* obj;
    if (!part->offset) {
        if (file && !part->num_extents)
            return epic_refuse_cmd("A file of 0 extents cannot be registered");
        int space = file ? EPIC_MEMORY_SLM : part->space;
        if (space != EPIC_MEMORY_SLM && (space <= EPIC_UNIT_ARM || space >= EPIC_NUM_UNITS))
            return epic_refuse_cmd("invalid object memory space %d", space);
        if (part->key >= EPIC_DEVICE_KEY_BASE)
            return epic_refuse_cmd("reserved device key %lu", part->key);
        uint64_t key = req->cmd.opcode == Object_Write_Opcode ? part->key : n->next_key++;
        obj = begin_upload(table, key, bytes, space);
        if (!obj)
            return NVME_INVALID_FIELD | NVME_DNR;
        if (file) {
            obj->file_size = req->cmd.total;
            obj->nr = part->num_extents;
        }
    } else {
        obj = acquire_object(table, part->key, true);
        if (!obj)
            return epic_refuse_cmd("no upload in progress for key %lu", part->key);
    }

    uint16_t status;
    if (bytes != obj->buf_num_bytes || !piece_follows(bytes, obj->received, part->offset, part->len))
        status = epic_refuse_cmd("invalid piece of %u bytes at byte %lu of object %lu",
                                 part->len, part->offset, obj->key);
    else
        status = copy_host(&req->cmd, obj->buf + part->offset, part->len, false);
    if (!status && (obj->received += part->len) == bytes) {
        if (file && set_file_offset(n->flash.size, obj))
            status = NVME_INVALID_FIELD | NVME_DNR;
        else
            obj->state = Obj_Ready;
    }
    req->completion.result = obj->key;
    release_object(obj, status != NVME_SUCCESS);
    return status;
}

uint16_t epic_read_object(Controller* n, NvmeRequest* req) {
    const ObjectTransfer* cmd = &req->cmd.transfer;
    CsdObj* obj = acquire_object(n->slm_table, cmd->key, false);
    if (!obj)
        return epic_refuse_cmd("read of key %lu, which names no object", cmd->key);
    uint16_t status;
    CsdObjState state = obj->state;
    if (state == Obj_Ready && cmd->offset > obj->buf_num_bytes) {
        status = epic_refuse_cmd("read at byte %lu of key %lu, an object of %lu bytes", cmd->offset,
            cmd->key, obj->buf_num_bytes);
    } else if (state == Obj_Ready) {
        req->completion.result = obj->buf_num_bytes;
        status = copy_host(&req->cmd, obj->buf + cmd->offset,
            MIN(cmd->len, obj->buf_num_bytes - cmd->offset), true);
    } else {
        status = epic_refuse_cmd("read of key %lu, the result of a call that %s", cmd->key,
            state == Obj_Failed ? "failed" : "has not ended");
    }
    bool consumed = !status && obj->consume_on_read && cmd->len >= obj->buf_num_bytes - cmd->offset;
    release_object(obj, consumed);
    return status;
}

uint16_t epic_release_object(Controller* n, NvmeCmd* cmd) {
    GlobalObjTable* table = cmd->release.file ? n->file_table : n->slm_table;
    if (!deactivate_global_obj(table, cmd->release.key))
        return epic_refuse_cmd("release of key %lu, which names no object", cmd->release.key);
    return NVME_SUCCESS;
}
