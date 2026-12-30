// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include <string.h>

#include "bbssd/ftl.h"
#include "recorder.h"
#include "program.h"
#include "replay.h"
#include "scheduler.h"
#include "epic_hash.h"
#include "timing.h"
#include "epic_die.h"
#include "device_memory.h"
#include "controller.h"
#include "commands.h"
#include "file_io.h"

TraceRecorder* trace_recorder;

static ProgramInstance* as_pi(intptr_t instance) { return (ProgramInstance*)instance; }

__attribute__((noreturn, format(printf, 3, 4)))
static void fail_call(ProgramInstance* pi, int status, const char* format, ...) {
    va_list args;
    va_start(args, format);
    report_call_end(pi, format, args);
    va_end(args);
    pi->status = status;
    pi->ended = true;
    if (this_context()->worker_exit)
        longjmp(*this_context()->worker_exit, 1);
    aco_exit();
}

static void count(int64_t* stat, int64_t value) { __atomic_fetch_add(stat, value, __ATOMIC_RELAXED); }

static void wait_until(epic_ns_t time_ns) {
    suspend_for((Wait) { WAIT_TIME, .time = time_ns }, true);
}

void epic_spawn(intptr_t instance, int32_t node, EpicNodeFunc fn) {
    ProgramInstance* pi = as_pi(instance);
    start_fiber(this_context(), pi, &pi->nodes[node], fn, node);
    yield_once();
}

void epic_join(intptr_t instance, int32_t node) {
    if (!as_pi(instance)->nodes[node].stack)
        epic_die("epic_join of node %d, which this call has not spawned; the exec spawns every "
            "node before any node joins it", node);
    suspend_for((Wait) { WAIT_NODE, .node = node }, false);
}

void epic_assert_fail(intptr_t instance, void* condition, intptr_t value) {
    fail_call(as_pi(instance), EPIC_CALL_ASSERT_FAILED, "the run does not satisfy '%s' (value %ld)",
              (const char*)condition, value);
}

void _mlir_ciface_epic_frame(EpicByteBuffer* out, intptr_t instance) {
    ProgramInstance* pi = as_pi(instance);
    *out = epic_byte_buffer(pi->frame, pi->desc->frame_bytes);
}

void _mlir_ciface_epic_call_data(EpicByteBuffer* out, intptr_t instance) {
    ProgramInstance* pi = as_pi(instance);
    *out = epic_byte_buffer(pi->data, pi->desc->data_bytes);
}

void _mlir_ciface_epic_alloc(EpicByteBuffer* out, intptr_t instance, intptr_t bytes,
                             intptr_t alignment, int32_t space) {
    ProgramInstance* pi = as_pi(instance);
    void* base = NULL;
    if (bytes >= 0)
        base = alloc_block(bytes, alignment, space);
    if (space == EPIC_MEMORY_STAGING || space == EPIC_MEMORY_FLASH_PAGES)
        space = EPIC_MEMORY_SLM;
    if (!base)
        fail_call(pi, EPIC_CALL_NO_STORAGE, "epic_alloc cannot allocate %ld bytes in %s memory",
            bytes, memory_name(space));
    Block* block = g_new(Block, 1);
    *block = (Block) { base, bytes, space };
    pthread_spin_lock(&pi->lock);
    g_hash_table_insert(pi->blocks, base, block);
    pthread_spin_unlock(&pi->lock);
    *out = epic_byte_buffer(base, bytes);
}

void epic_release(intptr_t instance, intptr_t address) {
    ProgramInstance* pi = as_pi(instance);
    if (!address)
        return;
    Block* block;
    pthread_spin_lock(&pi->lock);
    bool held = g_hash_table_steal_extended(pi->blocks, (void*)address, NULL, (gpointer*)&block);
    pthread_spin_unlock(&pi->lock);
    if (!held)
        epic_die("epic_release of %p, which no epic_alloc of this call returned", (void*)address);
    if (!pi->n->timed && !flash_pages(block->base))
        memset(block->base, 0xa5, block->bytes);
    destroy_block(block);
}

static const CsdObj* open_slm_argument(ProgramInstance* pi, int32_t position) {
    CsdObj* global = pi->globals[position].object;
    if (global->state == Obj_Not_Ready) {
        pi->stats.open_waits++;
        suspend_for((Wait) { WAIT_OBJECT, .object = global }, false);
    }
    if (global->state == Obj_Failed)
        fail_call(pi, EPIC_CALL_INPUT_FAILED, "params[%d] is key %lu, the result of a call that "
            "failed", position, global->key);
    return global;
}

void _mlir_ciface_epic_global_open(EpicByteBuffer* out, intptr_t instance, int32_t position) {
    ProgramInstance* pi = as_pi(instance);
    const CsdObj* obj = pi->globals[position].object;
    EpicParamDesc param = pi->desc->params[position];
    if (param.space == EPIC_MEMORY_FLASH) {
        if (!pi->globals[position].layout)
            pi->globals[position].layout = replay_layout(pi, position);
        *out = epic_byte_buffer(&pi->globals[position], obj->file_size);
        return;
    }
    if (param.space == EPIC_MEMORY_SLM && !param.result)
        obj = open_slm_argument(pi, position);
    *out = epic_byte_buffer(obj->buf, obj->buf_num_bytes);
}

void _mlir_ciface_epic_global_create(EpicByteBuffer* out, intptr_t instance, int32_t position,
                                     intptr_t bytes) {
    ProgramInstance* pi = as_pi(instance);
    CsdObj* obj = pi->globals[position].object;
    if (obj->buf)
        epic_die("epic_global_create on params[%d], which already holds the object at key %lu",
            position, pi->globals[position].object->key);
    obj->buf_num_bytes = bytes;
    if (!alloc_content(obj))
        fail_call(pi, EPIC_CALL_NO_STORAGE, "epic_global_create cannot hold %ld bytes for "
            "params[%d]", bytes, position);
    *out = epic_byte_buffer(obj->buf, bytes);
}

static int by_key(const void* a, const void* b) {
    uint64_t left = (*(CsdObj* const*)a)->key;
    uint64_t right = (*(CsdObj* const*)b)->key;
    return (left > right) - (left < right);
}

static int objects_by_key(ProgramInstance* pi, const int32_t* positions, int count, CsdObj** sorted) {
    for (int i = 0; i < count; i++) {
        sorted[i] = pi->globals[positions[i]].object;
    }
    qsort(sorted, count, sizeof(*sorted), by_key);
    int distinct = 0;
    for (int i = 0; i < count; i++) {
        if (distinct == 0 || sorted[distinct - 1] != sorted[i])
            sorted[distinct++] = sorted[i];
    }
    return distinct;
}

void epic_lock(intptr_t instance, const int32_t* positions, int32_t count) {
    ProgramInstance* pi = as_pi(instance);
    CsdObj* objects[count];
    int distinct = objects_by_key(pi, positions, count, objects);
    for (int i = 0; i < distinct; i++) {
        ProgramInstance* holder = NULL;
        while (!atomic_compare_exchange_strong(&objects[i]->holder, &holder, pi)) {
            pi->stats.lock_waits++;
            suspend_for((Wait) { WAIT_MUTEX, .object = objects[i] }, false);
            holder = NULL;
        }
    }
}

void epic_unlock(intptr_t instance, const int32_t* positions, int32_t count) {
    ProgramInstance* pi = as_pi(instance);
    CsdObj* objects[count];
    int distinct = objects_by_key(pi, positions, count, objects);
    for (int i = 0; i < distinct; i++) {
        if (objects[i]->holder != pi)
            epic_die("epic.unlock of key %lu, whose mutex this call does not hold", objects[i]->key);
        objects[i]->holder = NULL;
    }
}

static const Binding* flash_binding(const ProgramInstance* pi, intptr_t address) {
    uintptr_t offset = (uintptr_t)address - (uintptr_t)pi->globals;
    if (offset % sizeof(Binding) || offset / sizeof(Binding) >= (size_t)pi->desc->num_params)
        epic_die("unbound flash address %p", (void*)address);
    const Binding* binding = &pi->globals[offset / sizeof(Binding)];
    if (!binding->layout)
        epic_die("unopened flash address %p", (void*)address);
    return binding;
}

static EpicFtlTask* acquire_read_task(FtlTaskList* idle) {
    enum { TASKS_PER_GROWTH = 256 };
    if (TAILQ_EMPTY(idle)) {
        EpicFtlTask* tasks = g_new0(EpicFtlTask, TASKS_PER_GROWTH);
        for (int i = 0; i < TASKS_PER_GROWTH; i++) {
            TAILQ_INSERT_TAIL(idle, &tasks[i], entry);
        }
    }
    EpicFtlTask* task = TAILQ_FIRST(idle);
    TAILQ_REMOVE(idle, task, entry);
    return task;
}

intptr_t epic_flash_read_pages(intptr_t instance, intptr_t source_address, intptr_t offset,
                               intptr_t bytes, intptr_t destination_address, intptr_t capacity) {
    ProgramInstance* pi = as_pi(instance);
    const Binding* binding = flash_binding(pi, source_address);
    const CsdObj* file = binding->object;
    const CsdObj* layout = binding->layout;
    if (!range_within(file->file_size, offset, bytes))
        epic_die("epic_flash_read names %ld bytes at offset %ld of %p, which no bound flash "
            "object holds; the flash range ends past the end of the file", bytes, offset,
            (void*)source_address);
    if (bytes) {
        uint64_t prefix = offset % FLASH_PAGE_BYTES;
        offset -= prefix;
        bytes = (bytes + prefix + FLASH_PAGE_BYTES - 1) & ~(uint64_t)(FLASH_PAGE_BYTES - 1);
    }
    if (bytes > capacity)
        epic_die("FTL read needs %ld bytes of page storage, buffer holds %ld", bytes, capacity);
    EpicFtlTask* task = acquire_read_task(&this_context()->idle_tasks);
    *task = (EpicFtlTask) {
        .buf = (void*)destination_address,
        .file = file,
        .offset = offset,
        .size = bytes,
        .issuer = this_fiber(),
        .number = ++pi->stats.flash_reads,
    };
    if (pi->n->timed) {
        epic_ns_t now = mark_free(this_context());
        Ends* reads = &this_fiber()->ftl_reads;
        int depth = pi->n->ftl_depth;
        epic_ns_t issue = issue_time(reads, depth, now);
        uint64_t run;
        for (int64_t done = 0; done < bytes; done += run) {
            uint64_t start = file_run(layout, offset + done, bytes - done, &run, NULL);
            if (bytes == FLASH_PAGE_BYTES && layout == file)
                task->page = (uint8_t*)pi->n->flash.data + start;
            epic_ns_t completed = time_flash_read(pi->n, now, issue, start, run);
            task->expire_time = MAX(task->expire_time, completed);
        }
        add_end(reads, task->expire_time);
    }
    if (bytes > FLASH_PAGE_BYTES && flash_pages(task->buf))
        epic_read(pi->n, task);
    TAILQ_INSERT_TAIL(&pi->reads, task, entry);
    pi->stats.flash_bytes += bytes;
    return task->number;
}

static void wait_flash(intptr_t instance, intptr_t token, EpicByteBuffer* page) {
    ProgramInstance* pi = as_pi(instance);
    epic_ns_t completed = 0;
    if (pi->n->timed)
        completed = mark_free(this_context());
    else
        aco_yield();
    EpicFtlTask* task;
    TAILQ_FOREACH(task, &pi->reads, entry) {
        if (task->number == token)
            break;
    }
    if (page && (!task || task->size > FLASH_PAGE_BYTES))
        epic_die("expected an outstanding single-page read");
    if (task) {
        void* data = task->buf;
        if (page && task->size && (pi->n->flash.fd >= 0 || replay_staging(data))) {
            data = task->page;
            if (!data) {
                uint64_t run;
                uint64_t start = file_run(task->file, task->offset, task->size, &run, NULL);
                data = (uint8_t*)pi->n->flash.data + start;
            }
        } else if (!replay_staging(data) && (task->size <= FLASH_PAGE_BYTES || !flash_pages(data))) {
            epic_read(pi->n, task);
        }
        if (page)
            *page = epic_byte_buffer(data, task->size);
        completed = MAX(completed, task->expire_time);
        TAILQ_REMOVE(&pi->reads, task, entry);
        TAILQ_INSERT_HEAD(&this_context()->idle_tasks, task, entry);
    }
    if (pi->n->timed)
        wait_until(completed);
}

void epic_flash_wait(intptr_t instance, intptr_t token) {
    wait_flash(instance, token, NULL);
}

void _mlir_ciface_epic_flash_wait_page(EpicByteBuffer* page, intptr_t instance, intptr_t token) {
    wait_flash(instance, token, page);
}

static void observe_op(enum ReplayKind kind, const void* site, const void* from, intptr_t to,
                       int64_t bytes_or_token) {
    if (trace_recorder && this_context()->worker_exit)
        trace_recorder->worker_op(kind, site, from, (const void*)to, bytes_or_token);
}

static Ends* own_dmas(void) {
    RtContext* rt_ctx = this_context();
    return rt_ctx->worker_exit ? &rt_ctx->worker_dmas : &this_fiber()->dmas;
}

intptr_t epic_dma_start(intptr_t instance, epic_unit_id_t unit_id, int32_t direction,
                        intptr_t source_address, intptr_t destination_address, intptr_t bytes) {
    if (bytes <= 0)
        return 0;
    ProgramInstance* pi = as_pi(instance);
    void* destination = (void*)destination_address;
    bool outbound = direction == EPIC_DMA_LOCAL_TO_SLM;
    int64_t token;
    if (pi->n->timed) {
        token = replay_task_dma(this_fiber(), unit_id, outbound ? destination : NULL, bytes);
    } else {
        observe_op(outbound ? REPLAY_DMA_OUT : REPLAY_DMA_IN, __builtin_return_address(0),
                   (const void*)source_address, destination_address, bytes);
        memcpy(destination, (const void*)source_address, bytes);
        if (outbound && trace_recorder && trace_recorder->task_dma_out && !this_context()->worker_exit)
            trace_recorder->task_dma_out(this_fiber(), destination, bytes);
        token = add_end(own_dmas(), 0);
    }
    count(&pi->stats.dma_starts, 1);
    count(&pi->stats.dma_bytes, bytes);
    return token;
}

void epic_dma_wait(intptr_t instance, intptr_t token) {
    if (token)
        observe_op(REPLAY_WAIT_DMA, __builtin_return_address(0), NULL, 0, token);
    if (as_pi(instance)->n->timed) {
        mark_free(this_context());
        wait_until(issue_end(&this_fiber()->dmas, token));
    } else if (!this_context()->worker_exit) {
        yield_once();
    }
    count(&as_pi(instance)->stats.dma_waits, 1);
}

static int64_t page_index(const ProgramInstance* pi, epic_ppa_t phys, const char* entry) {
    int64_t page = block_space_page(pi->n, phys);
    if (page < 0)
        epic_die("%s names physical page %#lx, which is no page of the block space", entry,
            (long)phys);
    return page;
}

void epic_ppn_translate(intptr_t instance, intptr_t source_address, intptr_t first_page,
                        const epic_lpn_t* lpn, intptr_t count, epic_ppa_t* phys) {
    ProgramInstance* pi = as_pi(instance);
    const Binding* binding = flash_binding(pi, source_address);
    const CsdObj* file = binding->object;
    const CsdObj* layout = binding->layout;
    int64_t pages = FLASH_PAGES(layout->file_size);
    int64_t first = 0, end = 0;
    uint64_t base = 0;
    uint32_t extent = 0;
    for (int64_t i = 0; i < count; i++) {
        int64_t page = first_page + (lpn ? lpn[i] : i);
        if (page < 0 || page >= pages)
            epic_die("epic_ppn_translate entry %ld names logical page %ld, which no bound flash "
                "object holds; the page lies outside the file", i, page);
        if (page < first || page >= end) {
            uint64_t run;
            base = file_run(layout, page * FLASH_PAGE_BYTES, UINT64_MAX, &run, &extent);
            first = page;
            end = first + run / FLASH_PAGE_BYTES;
        }
        uint64_t offset = base + (page - first) * FLASH_PAGE_BYTES;
        // Timing uses the recorded page. Only a live read needs the extent to locate the bytes.
        phys[i] = layout != file ? ((offset / FLASH_PAGE_BYTES << 32) | extent) :
            (uintptr_t)pi->n->flash.data + offset;
    }
    pi->stats.ppn_translates++;
    pi->stats.ppn_translate_bytes += count * FLASH_PAGE_BYTES;
}

void epic_ppn_partition(intptr_t instance, const epic_ppa_t* phys, intptr_t pages, intptr_t workers,
                        epic_ordinal_t* group, epic_ppa_t* group_phys, epic_ordinal_t* starts) {
    ProgramInstance* pi = as_pi(instance);
    epic_ordinal_t* worker_of = g_new(epic_ordinal_t, pages);
    epic_ordinal_t next[workers];
    memset(starts, 0, (workers + 1) * sizeof(*starts));
    for (int64_t p = 0; p < pages; p++) {
        int64_t page = page_index(pi, phys[p], "epic_ppn_partition");
        int64_t channel;
        switch (pi->n->grouping) {
        case INTERLEAVE: channel = p % workers; break;
        case BLOCK: channel = p / ((pages + workers - 1) / workers); break;
        case ROTATE: channel = epic_flash_channel(page, pi->n->channels); break;
        case SHUFFLE: channel = epic_flash_channel(epic_splitmix64(page), pi->n->channels); break;
        default: __builtin_unreachable();
        }
        if (channel >= workers)
            epic_die("epic_ppn_partition: page %ld lies on channel %ld, and the launch runs %ld workers, "
                "so no worker reads it", page, channel, workers);
        worker_of[p] = channel;
        starts[worker_of[p] + 1]++;
    }
    for (int64_t worker = 0; worker < workers; worker++) {
        next[worker] = starts[worker];
        starts[worker + 1] += starts[worker];
    }
    for (int64_t p = 0; p < pages; p++) {
        epic_ordinal_t at = next[worker_of[p]]++;
        group[at] = p;
        group_phys[at] = phys[p];
    }
    g_free(worker_of);
    pi->stats.ppn_partitions++;
}

static void check_in_kernel(const char* entry) {
    if (!this_context()->worker_exit)
        epic_die("%s outside a kernel", entry);
}

static void check_range(const char* entry, intptr_t entries, intptr_t start, intptr_t bytes) {
    if (start < 0 || bytes < 0 || start + bytes > entries * FLASH_PAGE_BYTES)
        epic_die("%s of %ld bytes at %ld of a table of %ld pages", entry, bytes, start, entries);
}

void epic_ppn_sense(intptr_t instance, const epic_ppa_t* phys, intptr_t entries, intptr_t start,
                    intptr_t bytes) {
    ProgramInstance* pi = as_pi(instance);
    check_in_kernel("epic_ppn_sense");
    check_range("epic_ppn_sense", entries, start, bytes);
    bool timed = pi->n->timed;
    epic_ns_t now = timed ? mark_free(this_context()) : 0;
    for (int64_t at = start; at < start + bytes; at += FLASH_PAGE_BYTES - at % FLASH_PAGE_BYTES) {
        observe_op(REPLAY_SENSE, __builtin_return_address(0), &phys[at / FLASH_PAGE_BYTES], 0,
            FLASH_PAGE_BYTES);
        if (timed)
            ssd_sense(pi->n->ssd, get_maptbl_ent(pi->n->ssd,
                page_index(pi, phys[at / FLASH_PAGE_BYTES], "epic_ppn_sense")), now);
        count(&pi->stats.ppn_senses, 1);
    }
}

intptr_t epic_ppn_read(intptr_t instance, const epic_ppa_t* phys, intptr_t entries,
                       intptr_t start, intptr_t bytes, intptr_t destination) {
    ProgramInstance* pi = as_pi(instance);
    check_in_kernel("epic_ppn_read");
    check_range("epic_ppn_read", entries, start, bytes);
    RtContext* rt_ctx = this_context();
    bool timed = pi->n->timed;
    epic_ns_t now = timed ? mark_free(rt_ctx) : 0;
    epic_ns_t completed = now;
    int64_t token = 0;
    uint8_t* out = (uint8_t*)destination;
    for (int64_t at = start; at < start + bytes;) {
        epic_ppa_t page = phys[at / FLASH_PAGE_BYTES];
        int64_t within = at % FLASH_PAGE_BYTES;
        int64_t run = MIN(FLASH_PAGE_BYTES - within, start + bytes - at);
        int64_t lpn = page_index(pi, page, "epic_ppn_read");
        if (timed) {
            epic_ns_t page_end = time_worker_read(pi->n, now, lpn, run);
            completed = MAX(completed, page_end);
        }
        observe_op(REPLAY_READ, __builtin_return_address(0), &phys[at / FLASH_PAGE_BYTES], destination, run);
        const uint8_t* src = block_space_data(pi, page);
        memcpy(out, src + within, run);
        out += run;
        at += run;
        token = add_end(&rt_ctx->worker_reads, completed);
        count(&pi->stats.ppn_reads, 1);
    }
    count(&pi->stats.ppn_read_bytes, bytes);
    return token;
}

void epic_ppn_wait(intptr_t instance, intptr_t token) {
    check_in_kernel("epic_ppn_wait");
    if (token)
        observe_op(REPLAY_WAIT_READ, __builtin_return_address(0), NULL, 0, token);
    if (!as_pi(instance)->n->timed)
        return;
    RtContext* rt_ctx = this_context();
    epic_ns_t now = mark_free(rt_ctx);
    spin_until(MAX(now, issue_end(&rt_ctx->worker_reads, token)));
}

intptr_t epic_dispatch_kernel(intptr_t instance, epic_unit_id_t unit_id, int32_t kernel_index,
                              void* args, intptr_t args_bytes, intptr_t workers) {
    ProgramInstance* pi = as_pi(instance);
    bool accelerator = unit_id != pi->desc->kernel_unit_id;
    if ((unsigned)unit_id >= EPIC_NUM_UNITS)
        epic_die("invalid kernel unit %d", unit_id);
    const EpicKernelTable* table = &pi->desc->kernels[unit_id];
    if (kernel_index < 0 || kernel_index >= table->count)
        epic_die("epic_dispatch_kernel names kernel %d of unit %s, whose entry table holds %ld",
                 kernel_index, unit_kind(unit_id), table->count);
    EpicKernelFunc entry = table->entries ? table->entries[kernel_index] : NULL;
    if (!accelerator && !entry)
        epic_die("the runtime cannot run kernel %d of unit %s: the program holds no entry table of that unit",
                 kernel_index, unit_kind(unit_id));
    if (workers < 1 || workers > pi->desc->kernel_workers)
        epic_die("epic.dispatch_kernel of %ld workers; the program's descriptor states %d workers",
            workers, pi->desc->kernel_workers);
    KernelLaunch* launch = TAILQ_FIRST(&pi->free_launches);
    if (!launch)
        epic_die("%d kernels are outstanding, which is the queue depth the program's descriptor "
            "states", pi->desc->kernel_queue_depth);
    TAILQ_REMOVE(&pi->free_launches, launch, entry_in_queue);
    // The low word selects the slot, the high word distinguishes successive uses.
    uint64_t generation = pi->stats.kernel_dispatches++;
    *launch = (KernelLaunch) {
        .handle = (generation << 32) | (launch - pi->launches + 1),
        .pi = pi,
        .node = this_fiber()->node,
        .number = this_fiber()->launches++,
        .unit_id = unit_id,
        .kernel_index = kernel_index,
        .entry = entry,
        .args = args,
        .args_bytes = args_bytes,
        .workers = workers,
    };
    if (pi->n->timed) {
        const EpicResource* core = unit_resource(pi->n->resources, EPIC_RESOURCE_CORE, unit_id);
        if (!core || !core->rows)
            epic_die("no cores configured for %s", unit_kind(unit_id));
        epic_ns_t start = mark_free(this_context()) + workers * (epic_ns_t)core->fixed;
        launch->start_time = start;
        launch->workers_left = workers;
        if (accelerator)
            queue_replay(launch);
        spin_until(start);
        if (!accelerator)
            queue_launch(launch);
        return launch->handle;
    }
    launch->done = true;
    if (accelerator)
        trace_recorder->launch(launch);
    else
        for (intptr_t worker = 0; worker < workers; worker++)
            run_worker(this_context(), entry, pi, worker, args);
    return launch->handle;
}

void epic_await_kernel(intptr_t instance, intptr_t handle) {
    ProgramInstance* pi = as_pi(instance);
    uint32_t index = (uint32_t)handle - 1;
    if (index >= (uint32_t)pi->desc->kernel_queue_depth || pi->launches[index].handle != handle)
        epic_die("epic_await_kernel of handle %ld, which names no outstanding launch", handle);
    KernelLaunch* launch = &pi->launches[index];
    if (launch->trace) {
        mark_free(this_context());
        write_replayed_outputs(launch);
    }
    suspend_for((Wait) { WAIT_LAUNCH, .launch = launch }, launch->trace);
    launch->handle = 0;
    TAILQ_INSERT_HEAD(&pi->free_launches, launch, entry_in_queue);
}
