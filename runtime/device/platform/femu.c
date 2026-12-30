// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "bbssd/ftl.h"
#include "commands.h"
#include "controller.h"

static EpicDeviceConfig config;
static Controller ctrl;

static char* load_model(const char* path, EpicNandGeometry* geometry) {
    char* error = load_resources(&ctrl, path, true);
    if (!error) {
        const struct ssdparams* nand = &ctrl.resources->nand;
        *geometry = (EpicNandGeometry){nand->nchs, nand->luns_per_ch, nand->page_bytes};
    }
    return error;
}

static void configure(const EpicDeviceConfig* given) {
    config = *given;
    ctrl.flash = (FlashImage){ .data = config.flash, .size = config.flash_bytes, .fd = config.flash_fd };
    configure_device(&ctrl);
}

static uint64_t nand_op(EpicNandOp op, int channel, int die, uint64_t start_ns, uint64_t duration_ns,
                        uint64_t* channel_free, uint64_t* die_free) {
    return ssd_nand(ctrl.ssd, op, channel, die, start_ns, duration_ns,
                    channel_free, die_free);
}

static void start(void) {
    start_device(&ctrl);
}

uint16_t copy_host(const NvmeCmd* cmd, void* data, uint32_t len, bool to_host) {
    (void)cmd;
    return len ? config.copy(config.host, data, len, to_host) : NVME_SUCCESS;
}

static void submit(const void* command, void* tag) {
    submit_device(&ctrl, command, tag);
}

static EpicDeviceState poll(EpicDeviceCompletion* completion) {
    return poll_device(&ctrl, NULL, completion);
}

const EpicDeviceOps epic_device = {
    .version = EPIC_DEVICE_VERSION,
    .load_resources = load_model,
    .configure = configure,
    .start = start,
    .nand = nand_op,
    .submit = submit,
    .poll = poll,
};
