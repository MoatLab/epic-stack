// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include <fcntl.h>
#include <liburing.h>
#include <linux/fiemap.h>
#include <linux/fs.h>
#include <linux/nvme_ioctl.h>
#include <pthread.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

#include "host.h"

#define QUEUE_ENTRIES 1024

// The transport to a device of the Linux NVMe driver. EPIC_NVME_NAMESPACE names the
// namespace's block device. Commands go through its generic character device.
static int device_fd;
static dev_t block_device;
static uint32_t max_transfer;
static pthread_key_t thread_ring;

static void close_ring(void* ring) {
    io_uring_queue_exit(ring);
    free(ring);
}

static uint32_t queue_limit(const char* name) {
    char path[96];
    unsigned value;
    snprintf(path, sizeof(path), "/sys/dev/block/%u:%u/queue/%s", major(block_device), minor(block_device), name);
    FILE* file = fopen(path, "r");
    if (!file || fscanf(file, "%u", &value) != 1) {
        fprintf(stderr, "Cannot read %s\n", path);
        exit(1);
    }
    fclose(file);
    return value;
}

static void open_device(void) {
    const char* path = getenv("EPIC_NVME_NAMESPACE");
    unsigned controller, namespace;
    int end = 0;
    if (!path || sscanf(path, "/dev/nvme%un%u%n", &controller, &namespace, &end) != 2 || path[end]) {
        fprintf(stderr, "EPIC_NVME_NAMESPACE is '%s', not a namespace such as /dev/nvme0n1\n", path ? path : "");
        exit(1);
    }
    struct stat st;
    char generic[32];
    snprintf(generic, sizeof(generic), "/dev/ng%un%u", controller, namespace);
    if (stat(path, &st)) {
        perror(path);
        exit(1);
    }
    block_device = st.st_rdev;
    // Any page of a buffer may be a segment of its own, and the first may be partial.
    uint32_t by_segments = (queue_limit("max_segments") - 1) * FLASH_PAGE_BYTES;
    uint32_t by_bytes = queue_limit("max_hw_sectors_kb") * 1024;
    max_transfer = by_segments < by_bytes ? by_segments : by_bytes;
    device_fd = open(generic, O_RDWR | O_CLOEXEC);
    if (device_fd < 0) {
        perror(generic);
        exit(1);
    }
    if (ioctl(device_fd, NVME_IOCTL_ID) != 1) {
        fprintf(stderr, "%s is not namespace 1, which every command names\n", path);
        exit(1);
    }
    pthread_key_create(&thread_ring, close_ring);
}

static struct io_uring* get_ring(void) {
    struct io_uring* ring = pthread_getspecific(thread_ring);
    if (ring)
        return ring;
    ring = calloc(1, sizeof(*ring));
    int status = ring ? io_uring_queue_init(QUEUE_ENTRIES, ring, IORING_SETUP_SQE128 | IORING_SETUP_CQE32) : -ENOMEM;
    if (status) {
        fprintf(stderr, "io_uring_queue_init: %s\n", strerror(-status));
        exit(1);
    }
    pthread_setspecific(thread_ring, ring);
    return ring;
}

int epic_host_csd_fd(void) {
    static pthread_once_t opened = PTHREAD_ONCE_INIT;
    pthread_once(&opened, open_device);
    get_ring();
    return device_fd;
}

uint32_t epic_csd_max_transfer(void) {
    return max_transfer;
}

static struct fiemap* read_fiemap(int fd, uint64_t bytes) {
    // The kernel refuses a length of 0.
    uint64_t length = bytes ? bytes : 1;
    struct fiemap count = { .fm_length = length, .fm_flags = FIEMAP_FLAG_SYNC };
    if (ioctl(fd, FS_IOC_FIEMAP, &count))
        return NULL;
    struct fiemap* map = calloc(1, sizeof(*map) + count.fm_mapped_extents * sizeof(struct fiemap_extent));
    if (!map)
        return NULL;
    map->fm_length = length;
    map->fm_extent_count = count.fm_mapped_extents;
    if (ioctl(fd, FS_IOC_FIEMAP, map)) {
        free(map);
        return NULL;
    }
    return map;
}

static SrEntryDesc* file_extents(const struct fiemap* map, uint64_t bytes) {
    // These flags mark extents whose blocks do not hold the file's bytes.
    const uint32_t no_blocks = FIEMAP_EXTENT_UNKNOWN | FIEMAP_EXTENT_ENCODED | FIEMAP_EXTENT_NOT_ALIGNED
        | FIEMAP_EXTENT_UNWRITTEN;
    SrEntryDesc* extents = calloc(map->fm_mapped_extents + 1, sizeof(*extents));
    uint64_t end = 0;
    for (uint32_t i = 0; extents && i < map->fm_mapped_extents; i++) {
        const struct fiemap_extent* extent = &map->fm_extents[i];
        if (extent->fe_logical != end || extent->fe_flags & no_blocks)
            break;
        extents[i] = (SrEntryDesc){ .snsid = 1, .slba = extent->fe_physical / SECTOR_SIZE,
            .rpars.nlb = extent->fe_length / SECTOR_SIZE };
        end += extent->fe_length;
    }
    if (extents && end >= bytes)
        return extents;
    free(extents);
    return NULL;
}

uint64_t register_file_fd(int nvme_fd, int fd, const char* path, const struct stat* st) {
    uint64_t key = 0;
    struct fiemap* map = NULL;
    SrEntryDesc* extents = NULL;
    if (st->st_dev != block_device) {
        fprintf(stderr, "%s is not in a file system on the device (device %u:%u, not %u:%u)\n", path,
            major(st->st_dev), minor(st->st_dev), major(block_device), minor(block_device));
    } else if (!(map = read_fiemap(fd, st->st_size))) {
        fprintf(stderr, "%s: cannot read the file's extents: %s\n", path, strerror(errno));
    } else if (!(extents = file_extents(map, st->st_size))) {
        fprintf(stderr, "%s has a hole or an extent whose blocks do not hold its bytes\n", path);
    } else {
        // An empty file registers one extent of no blocks.
        uint32_t nr = map->fm_mapped_extents ? map->fm_mapped_extents : 1;
        key = register_file_extents(nvme_fd, extents, nr, st->st_size);
    }
    free(extents);
    free(map);
    return key;
}

// A command has no time limit: it may wait behind a long call. The kernel resets the device
// when a command exceeds its limit.
#define COMMAND_TIMEOUT_MS INT32_MAX

typedef struct {
    NvmeCmd cmd;
    uint32_t timeout, reserved;
} Passthru;

#ifndef NVME_URING_CMD_IO
#define NVME_URING_CMD_IO _IOWR('N', 0x80, Passthru)
#endif
static_assert(sizeof(Passthru) == _IOC_SIZE(NVME_URING_CMD_IO), "NVMe io_uring command layout");

int submit_command(int fd, const NvmeCmd* cmd, EpicCsdCompletion* done) {
    struct io_uring* ring = get_ring();
    struct io_uring_sqe* sqe = io_uring_get_sqe(ring);
    if (!sqe)
        return -1;
    *done = (EpicCsdCompletion){0};
    *sqe = (struct io_uring_sqe){ .opcode = IORING_OP_URING_CMD, .fd = fd,
        .cmd_op = NVME_URING_CMD_IO, .user_data = (uintptr_t)done };
    Passthru request = { .cmd = *cmd, .timeout = COMMAND_TIMEOUT_MS };
    memcpy(sqe->cmd, &request, sizeof(request));

    int ret;
    do
        ret = io_uring_submit(ring);
    while (ret == -EINTR || ret == -EAGAIN);
    if (ret < 0) {
        // The command stays in the ring and names a completion the caller would free.
        fprintf(stderr, "io_uring_submit: %s\n", strerror(-ret));
        exit(1);
    }
    return 0;
}

int epic_csd_wait(EpicCsdCompletion* done) {
    while (!done->completed) {
        struct io_uring_cqe* cqe;
        struct io_uring* ring = get_ring();
        int ret = io_uring_wait_cqe(ring, &cqe);
        if (ret == -EINTR)
            continue;
        if (ret < 0) {
            fprintf(stderr, "Error waiting for completion: %s\n", strerror(-ret));
            *done = (EpicCsdCompletion){ .res64 = EPIC_CSD_FAILED, .completed = true };
            break;
        }
        EpicCsdCompletion* ended = (EpicCsdCompletion*)(uintptr_t)cqe->user_data;
        if (cqe->res < 0)
            fprintf(stderr, "NVMe command failed: %s\n", strerror(-cqe->res));
        else if (cqe->res)
            fprintf(stderr, "NVMe command failed, status %#x\n", cqe->res);
        if (ended)
            *ended = (EpicCsdCompletion){
                .res64 = cqe->res ? EPIC_CSD_FAILED : cqe->big_cqe[0], .completed = true };
        io_uring_cqe_seen(ring, cqe);
    }
    return (int)done->res64;
}
