// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include <pthread.h>
#include <sys/queue.h>
#include <sys/random.h>
#include <unistd.h>

#include "host.h"

static int release_obj(int fd, uint64_t key, bool file) {
    NvmeCmd cmd = {
        .opcode = Object_Release_Opcode, .nsid = 1, .release = { .key = key, .file = file } };
    return send_cmd(fd, &cmd);
}

static uint64_t transfer(int fd, CsdOpcode opcode, ObjectTransfer piece, const void* data,
                         uint64_t total) {
    bool read = opcode == Object_Read_Opcode;
    uint64_t bytes = opcode == File_Bind_Opcode ? piece.num_extents * sizeof(SrEntryDesc) : total;
    if (!data && bytes)
        return EPIC_CSD_FAILED;
    Pieces p = first_piece(bytes, epic_csd_max_transfer());
    uint64_t res;
    do {
        if (p.offset && !read)
            piece.key = p.first;
        piece.offset = p.offset;
        piece.len = p.len;
        NvmeCmd cmd = { .opcode = opcode, .nsid = 1, .total = total,
            .ubuf = (uintptr_t)data + p.offset, .ubuf_len = p.len, .transfer = piece };
        res = submit_and_wait(fd, &cmd);
    } while (next_piece(&p, res) && (!read || p.offset < res));
    if (res == EPIC_CSD_FAILED && p.offset && !read)
        release_obj(fd, p.first, opcode == File_Bind_Opcode);
    return res;
}

uint64_t register_file_extents(int fd, const SrEntryDesc* extents, uint32_t nr, uint64_t bytes) {
    ObjectTransfer file = { .num_extents = nr };
    uint64_t key = transfer(fd, File_Bind_Opcode, file, extents, bytes);
    return key == EPIC_CSD_FAILED ? 0 : key;
}

static uint64_t next_key;

// A device may outlive this process and still hold objects under keys of earlier ones.
__attribute__((constructor)) static void choose_first_key(void) {
    uint64_t random;
    if (getrandom(&random, sizeof(random), 0) != sizeof(random)) {
        perror("getrandom");
        exit(1);
    }
    next_key = (1ull << 32) + random % (1ull << 62);
}

uint64_t epic_csd_new_key(void) { return __atomic_fetch_add(&next_key, 1, __ATOMIC_RELAXED); }

uint64_t epic_csd_upload(int fd, int32_t space, const void* buf, uint64_t len) {
    ObjectTransfer object = { .space = space };
    uint64_t key = transfer(fd, Object_Upload_Opcode, object, buf, len);
    return key == EPIC_CSD_FAILED ? 0 : key;
}

int epic_csd_write(int fd, uint64_t key, const void* buf, uint64_t len) {
    ObjectTransfer object = { .key = key, .space = EPIC_MEMORY_SLM };
    return transfer(fd, Object_Write_Opcode, object, buf, len) == EPIC_CSD_FAILED ? -1 : 0;
}

int64_t epic_csd_read(int fd, uint64_t key, void* buf, uint64_t len) {
    ObjectTransfer object = { .key = key };
    uint64_t size = transfer(fd, Object_Read_Opcode, object, buf, len);
    return size == EPIC_CSD_FAILED ? -1 : (int64_t)size;
}

int epic_csd_release(int fd, uint64_t key) { return release_obj(fd, key, false); }

typedef struct Binding {
    int fd;
    dev_t device;
    ino_t inode;
    uint64_t key, bytes;
    LIST_ENTRY(Binding) link;
} Binding;

static LIST_HEAD(, Binding) files = LIST_HEAD_INITIALIZER(files);
static pthread_mutex_t file_lock = PTHREAD_MUTEX_INITIALIZER;

static Binding* find_file(const struct stat* st) {
    Binding* file;
    LIST_FOREACH(file, &files, link)
        if (file->device == st->st_dev && file->inode == st->st_ino)
            return file;
    return NULL;
}

uint64_t epic_csd_bind_file(int fd, const char* path, uint64_t* bytes) {
    struct stat st;
    int input = open_input(path, &st);
    if (input < 0)
        return 0;
    pthread_mutex_lock(&file_lock);
    Binding* file = find_file(&st);
    if (file) {
        close(input);
    } else {
        file = malloc(sizeof(*file));
        uint64_t key = file ? register_file_fd(fd, input, path, &st) : 0;
        if (!key) {
            free(file);
            close(input);
            pthread_mutex_unlock(&file_lock);
            return 0;
        }
        *file = (Binding){ .fd = input, .device = st.st_dev, .inode = st.st_ino, .key = key, .bytes = st.st_size };
        LIST_INSERT_HEAD(&files, file, link);
    }
    uint64_t key = file->key;
    *bytes = file->bytes;
    pthread_mutex_unlock(&file_lock);
    return key;
}

static int unbind(int fd, Binding* file) {
    if (release_obj(fd, file->key, true))
        return -1;
    LIST_REMOVE(file, link);
    close(file->fd);
    free(file);
    return 0;
}

int epic_csd_unbind_file(int fd, const char* path) {
    struct stat st;
    if (stat(path, &st))
        return -1;
    pthread_mutex_lock(&file_lock);
    Binding* file = find_file(&st);
    int status = file ? unbind(fd, file) : -1;
    pthread_mutex_unlock(&file_lock);
    return status;
}

int epic_csd_release_file(int fd, uint64_t key) {
    pthread_mutex_lock(&file_lock);
    Binding* file;
    LIST_FOREACH(file, &files, link)
        if (file->key == key)
            break;
    int status = file ? unbind(fd, file) : release_obj(fd, key, true);
    pthread_mutex_unlock(&file_lock);
    return status;
}
