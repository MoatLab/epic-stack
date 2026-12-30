// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#define _GNU_SOURCE
#include <dlfcn.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "controller.h"
#include "commands.h"
#include "file_io.h"
#include "timing.h"
#include "recorder.h"
#include "program.h"
#include "epic_die.h"
#include "device_memory.h"

#define PROGRAM_SYMBOL "epic_csd_program"

static void release_program(gpointer data) {
    ActiveProgram* prog = data;
    if (--prog->ref_count)
        return;
    if (prog->dl_handle)
        dlclose(prog->dl_handle);
    if (prog->image)
        munmap(prog->image, prog->size);
    if (prog->file_fd >= 0)
        close(prog->file_fd);
    g_free(prog);
}

void epic_init_programs(Controller* n) {
    TAILQ_INIT(&n->csd_cpl_queue);
    n->prog_set = g_hash_table_new_full(g_direct_hash, g_direct_equal, NULL, release_program);
}

static ActiveProgram* lookup_program(Controller* n, uint16_t pind) {
    return g_hash_table_lookup(n->prog_set, GUINT_TO_POINTER(pind));
}

static ActiveProgram* put_program(Controller* n, uint16_t pind, int file_fd) {
    ActiveProgram* prog = g_new0(ActiveProgram, 1);
    prog->ref_count = 1;
    prog->file_fd = file_fd;
    g_hash_table_replace(n->prog_set, GUINT_TO_POINTER(pind), prog);
    return prog;
}

static uint16_t check_program(const Controller* n, const EpicProgramDesc* desc) {
    if (desc->abi_version != EPIC_PROGRAM_ABI_VERSION)
        return epic_refuse_cmd("program '%s' uses ABI %d, expected %d", desc->program, desc->abi_version,
                               EPIC_PROGRAM_ABI_VERSION);
    if (desc->page_bytes != FLASH_PAGE_BYTES)
        return epic_refuse_cmd("program '%s' was compiled under machine model '%s' for %ld-byte flash pages; "
                               "this runtime's pages are %d bytes", desc->program, desc->model, desc->page_bytes,
                               FLASH_PAGE_BYTES);
    for (int unit = 0; unit < EPIC_NUM_UNITS; unit++) {
        const EpicKernelTable* table = &desc->kernels[unit];
        if (unit == desc->kernel_unit_id || !table->count || n->replay)
            continue;
        if (n->timed || !trace_recorder)
            return epic_refuse_cmd("program '%s' requires an accelerator replay trace", desc->program);
        if (!table->layouts)
            return epic_refuse_cmd("recording '%s' requires accelerator kernel layouts", desc->program);
    }
    return NVME_SUCCESS;
}

static uint16_t activate(Controller* n, ActiveProgram* prog, uint16_t pind) {
    // Keep the fd open so dlopen cannot reuse the path for a different program.
    char path[32];
    snprintf(path, sizeof(path), "/proc/self/fd/%d", prog->file_fd);
    prog->dl_handle = dlopen(path, RTLD_NOW);
    const EpicProgramDesc* desc = prog->dl_handle ? dlsym(prog->dl_handle, PROGRAM_SYMBOL) : NULL;
    if (!desc)
        return epic_refuse_cmd("program %u: %s", pind, dlerror());
    uint16_t status = check_program(n, desc);
    if (status)
        return status;
    prog->desc = desc;
    return NVME_SUCCESS;
}

uint16_t epic_load_program(Controller* n, NvmeRequest* req) {
    const ProgLoad* load = &req->cmd.load;
    uint16_t pind = load->pind;
    if (load->unload) {
        g_hash_table_remove(n->prog_set, GUINT_TO_POINTER(pind));
        return NVME_SUCCESS;
    }

    ActiveProgram* prog = load->loff ? lookup_program(n, pind) : NULL;
    if (!load->numb || (load->loff && (!prog || !prog->image || prog->size != load->psize))
        || !piece_follows(load->psize, prog ? prog->loaded : 0, load->loff, load->numb))
        return epic_refuse_cmd("invalid program piece of %u bytes at byte %u of %u",
                               load->numb, load->loff, load->psize);

    if (!prog) {
        if (g_hash_table_size(n->prog_set) > UINT16_MAX)
            return epic_refuse_cmd("no free program index");
        while (lookup_program(n, n->next_program))
            n->next_program++;
        pind = n->next_program++;
        int fd = memfd_create("csd_program", MFD_CLOEXEC);
        if (fd < 0)
            return epic_refuse_cmd("program %u: memfd_create: %m", pind);
        char* image;
        if (ftruncate(fd, load->psize) ||
            (image = mmap(NULL, load->psize, PROT_WRITE, MAP_SHARED, fd, 0)) == MAP_FAILED) {
            uint16_t status = epic_refuse_cmd("program %u: mapping its shared object: %m", pind);
            close(fd);
            return status;
        }
        prog = put_program(n, pind, fd);
        prog->image = image;
        prog->size = load->psize;
    }
    uint16_t status = copy_host(&req->cmd, prog->image + load->loff, load->numb, false);
    if (!status && (prog->loaded += load->numb) == prog->size) {
        munmap(prog->image, prog->size);
        prog->image = NULL;
        status = activate(n, prog, pind);
    }
    if (status && !load->loff)
        g_hash_table_remove(n->prog_set, GUINT_TO_POINTER(pind));
    req->completion.result = pind;
    return status;
}

static ProgramInstance* new_program_instance(Controller* n, ActiveProgram* prog, NvmeRequest* req) {
    const EpicProgramDesc* desc = prog->desc;
    ProgramInstance* pi = g_new0(ProgramInstance, 1);
    prog->ref_count++;
    pi->n = n;
    pi->number = trace_recorder ? trace_recorder->num_calls++ : n->num_calls++;
    pi->program = prog;
    pi->desc = desc;
    pi->exec_req = req;
    pi->params = g_malloc((size_t)desc->num_params * sizeof(uint64_t) + desc->data_bytes);
    pi->globals = g_new0(Binding, desc->num_params);
    pi->data = desc->data_bytes ? (void*)(pi->params + desc->num_params) : NULL;
    pi->frame = g_malloc0(desc->frame_bytes);
    pi->status = EPIC_CALL_DONE;
    pi->nodes = g_new0(Fiber, desc->num_nodes);
    pthread_spin_init(&pi->lock, PTHREAD_PROCESS_PRIVATE);
    pi->blocks = g_hash_table_new_full(g_direct_hash, g_direct_equal, NULL, destroy_block);
    TAILQ_INIT(&pi->reads);
    pi->launches = g_new0(KernelLaunch, desc->kernel_queue_depth);
    TAILQ_INIT(&pi->launch_queue);
    TAILQ_INIT(&pi->free_launches);
    for (int i = 0; i < desc->kernel_queue_depth; i++)
        TAILQ_INSERT_TAIL(&pi->free_launches, &pi->launches[i], entry_in_queue);
    return pi;
}

static void complete_program_instance(Controller* n, ProgramInstance* pi) {
    pi->exec_req->completion.result = pi->status;
    push_cpl_req(n, pi->exec_req);

    g_hash_table_destroy(pi->blocks);
    g_free(pi->launches);
    g_free(pi->nodes);
    g_free(pi->frame);
    g_free(pi->globals);
    g_free(pi->params);
    release_program(pi->program);
    g_free(pi);
}

void push_cpl_req(Controller* n, NvmeRequest* req) { TAILQ_INSERT_TAIL(&n->csd_cpl_queue, req, csd_entry); }

static void add_call_stats(ProgCallStats* sum, const ProgCallStats* call) {
    for (size_t i = 0; i < sizeof(*sum) / sizeof(int64_t); i++) {
        ((int64_t*)sum)[i] += ((const int64_t*)call)[i];
    }
}

NvmeRequest* poll_csd_completion(Controller* n) {
    NvmeRequest* req;
    ProgramInstance* pi;

    while ((pi = ring_pop(n->rt_to_poller))) {
        n->running_calls--;
        add_call_stats(&n->call_stats, &pi->stats);
        if (n->timings)
            report_timed_call(pi);
        complete_program_instance(n, pi);
    }
    req = TAILQ_FIRST(&n->csd_cpl_queue);
    if (req)
        TAILQ_REMOVE(&n->csd_cpl_queue, req, csd_entry);
    return req;
}

static uint16_t get_direct_params(ProgramInstance* pi) {
    const NvmeCmd* cmd = &pi->exec_req->cmd;
    const ProgExec* exec = &cmd->exec;
    uint32_t count = exec_params_in_cmd(exec->param_num, exec->data_size);
    if (count)
        memcpy(pi->params, exec->param, count * sizeof(uint64_t));
    if (exec->data_size && exec_data_in_cmd(exec->data_size))
        memcpy(pi->data, exec->param, exec->data_size);
    uint32_t bytes = exec_buffer_bytes(exec->param_num, exec->data_size);
    return bytes ? copy_host(cmd, pi->params + count, bytes, false) : NVME_SUCCESS;
}

void report_call_end(const ProgramInstance* pi, const char* format, va_list args) {
    fprintf(stderr, "epic runtime: program '%s' ends the call: ", pi->desc->program);
    vfprintf(stderr, format, args);
    fputc('\n', stderr);
}

uint16_t epic_refuse_cmd(const char* format, ...) {
    va_list args;
    va_start(args, format);
    fputs("epic device: ", stderr);
    vfprintf(stderr, format, args);
    va_end(args);
    fputc('\n', stderr);
    return NVME_INVALID_FIELD | NVME_DNR;
}

__attribute__((format(printf, 2, 3))) static bool reject_call(ProgramInstance* pi, const char* format, ...) {
    va_list args;
    va_start(args, format);
    report_call_end(pi, format, args);
    va_end(args);
    pi->status = EPIC_CALL_BAD_BINDING;
    return false;
}

static bool bind_inputs(Controller* n, ProgramInstance* pi) {
    for (int i = 0; i < pi->desc->num_params; i++) {
        EpicParamDesc param = pi->desc->params[i];
        if (param.result)
            continue;
        bool is_file = param.space == EPIC_MEMORY_FLASH;
        CsdObj* obj = acquire_object(is_file ? n->file_table : n->slm_table, pi->params[i], false);
        if (!obj)
            return reject_call(pi, "params[%d] is key %lu, which names no %s object", i, pi->params[i],
                               is_file ? "flash" : memory_name(param.space));
        pi->globals[i].object = obj;
        if (!is_file && obj->space != param.space)
            return reject_call(pi, "params[%d] is key %lu, an object in %s memory, and the program reads it in %s",
                               i, pi->params[i], memory_name(obj->space), memory_name(param.space));
        if (is_file && trace_recorder && trace_recorder->file)
            trace_recorder->file(pi, i, obj);
    }
    return true;
}

static bool reserve_results(Controller* n, ProgramInstance* pi) {
    for (int i = 0; i < pi->desc->num_params; i++) {
        uint64_t key = pi->params[i];
        if (!pi->desc->params[i].result)
            continue;
        if (key < EPIC_DEVICE_KEY_BASE)
            pi->globals[i].object = create_object(n->slm_table, key, pi->desc->params[i].space, Obj_Not_Ready);
        if (pi->globals[i].object)
            continue;
        return reject_call(
            pi,
            "key %lu, under which the call creates a result, already names an "
            "object or is the device's to choose",
            key);
    }
    return true;
}

bool epic_exec_program(Controller* n, NvmeRequest* req) {
    const ProgExec* exec = &req->cmd.exec;
    ActiveProgram* program = lookup_program(n, req->cmd.pind);
    if (!program || !program->desc) {
        req->completion.status = epic_refuse_cmd("exec of program %u, which is not active", req->cmd.pind);
        return false;
    }
    const EpicProgramDesc* desc = program->desc;
    if (exec->param_num != (uint32_t)desc->num_params
        || exec->data_size != (uint32_t)desc->data_bytes) {
        req->completion.status = epic_refuse_cmd("program '%s' takes %d params[] entries and %d data bytes, and the "
            "call passes %u and %u", desc->program, desc->num_params, desc->data_bytes,
            exec->param_num, exec->data_size);
        return false;
    }

    ProgramInstance* pi = new_program_instance(n, program, req);
    bool accepted;
    if (get_direct_params(pi))
        accepted = reject_call(pi, "the memory holding its call record cannot be read");
    else
        accepted = bind_inputs(n, pi) && reserve_results(n, pi);
    if (!accepted) {
        for (int i = 0; i < desc->num_params; i++)
            if (pi->globals[i].object)
                release_object(pi->globals[i].object, desc->params[i].result);
        complete_program_instance(n, pi);
        return true;
    }
    if (n->running_calls)
        n->rt_round_robin = (n->rt_round_robin + 1) % n->num_rt;
    if (!ring_push(n->poller_to_rt[n->rt_round_robin], pi))
        epic_die("the ring of accepted calls is full");
    n->running_calls++;
    return true;
}

uint16_t epic_call_stats(Controller* n, NvmeCmd* cmd) {
    ProgCallStats stats = n->call_stats;
    n->call_stats = (ProgCallStats) { 0 };
    return copy_host(cmd, &stats, sizeof(stats), true);
}
