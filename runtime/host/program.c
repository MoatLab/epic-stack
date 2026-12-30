// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "host.h"

int open_input(const char* path, struct stat* st) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd >= 0 && !fstat(fd, st))
        return fd;
    perror(path);
    if (fd >= 0)
        close(fd);
    return -1;
}

void* map_file(int fd, uint64_t bytes, const char* path) {
    if (!bytes)
        return NULL;
    void* image = mmap(NULL, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    if (image == MAP_FAILED)
        perror(path);
    return image;
}

int epic_csd_load(int nvme_fd, const char* path) {
    struct stat st;
    int fd = open_input(path, &st);
    if (fd < 0)
        return -1;
    uint64_t psize = st.st_size;
    if (!psize || psize > UINT32_MAX) {
        fprintf(stderr, "%s: a program of %lu bytes cannot be loaded\n", path, psize);
        close(fd);
        return -1;
    }
    char* image = map_file(fd, psize, path);
    close(fd);
    if (image == MAP_FAILED)
        return -1;
    Pieces p = first_piece(psize, epic_csd_max_transfer());
    uint64_t res;
    do {
        NvmeCmd cmd = {
            .opcode = Prog_Load_Opcode, .nsid = 1,
            .ubuf = (uintptr_t)(image + p.offset), .ubuf_len = p.len,
            .load = { .pind = p.first, .psize = psize, .numb = p.len, .loff = p.offset } };
        res = submit_and_wait(nvme_fd, &cmd);
    } while (next_piece(&p, res));
    munmap(image, psize);
    if (res != EPIC_CSD_FAILED)
        return (int)p.first;
    if (p.offset)
        epic_csd_unload(nvme_fd, p.first);
    return -1;
}

int epic_csd_unload(int nvme_fd, uint16_t pind) {
    NvmeCmd cmd = {
        .opcode = Prog_Load_Opcode, .nsid = 1, .load = { .pind = pind, .unload = 1 } };
    return send_cmd(nvme_fd, &cmd);
}

int epic_csd_submit_exec(int nvme_fd, uint16_t pind, EpicCsdCompletion* done, const uint64_t* params,
                         uint32_t num_params, const void* data, uint32_t data_bytes, uint64_t* buffer) {
    NvmeCmd cmd = { .opcode = Prog_Execute_Opcode, .nsid = 1,
        .pind = pind, .exec = { .param_num = num_params, .data_size = data_bytes } };
    uint32_t params_in_cmd = exec_params_in_cmd(num_params, data_bytes);
    uint32_t params_in_buffer = num_params - params_in_cmd;
    if (params_in_cmd)
        memcpy(cmd.exec.param, params, params_in_cmd * sizeof(uint64_t));
    if (params_in_buffer)
        memcpy(buffer, params + params_in_cmd, params_in_buffer * sizeof(uint64_t));
    if (data_bytes)
        memcpy(exec_data_in_cmd(data_bytes) ? (void*)cmd.exec.param : (void*)(buffer + params_in_buffer),
               data, data_bytes);
    uint32_t buffer_bytes = exec_buffer_bytes(num_params, data_bytes);
    if (buffer_bytes) {
        cmd.ubuf = (uintptr_t)buffer;
        cmd.ubuf_len = buffer_bytes;
    }
    return submit_command(nvme_fd, &cmd, done);
}

int epic_csd_read_stats(int nvme_fd, ProgCallStats* stats) {
    NvmeCmd cmd = {
        .opcode = Prog_Stats_Opcode, .nsid = 1,
        .ubuf = (uintptr_t)stats, .ubuf_len = sizeof(*stats) };
    return send_cmd(nvme_fd, &cmd);
}
