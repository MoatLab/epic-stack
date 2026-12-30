// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include <fcntl.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "bbssd/ftl.h"
#include "resources.h"
#include "replay.h"
#include "timing.h"
#include "epic_die.h"
#include "controller.h"
#include "file_io.h"
#include "device_memory.h"

#define REPLAY_AHEAD_NS 10000

#define REPLAY_LOW_NS 5000

#define DMA_WINDOW_NS EPIC_BUS_BUCKET_NS

#define MAX_LAUNCHES 256

typedef struct {
    _Alignas(64) KernelLaunch* launches[MAX_LAUNCHES];
    uint64_t num_launches;
    uint64_t num_ended;
    const ReplayOp* op;
    epic_ns_t time;
    Ends reads, dmas;
    EpicSenseQueue* senses;
    DeadlineStats deadlines;
    _Alignas(64) _Atomic epic_ns_t next_time;
} ReplayCore;

typedef struct {
    int num_cores;
    ReplayCore* cores;
    ReplayTimes times;
    pthread_spinlock_t lock;
    Ends task_dmas;
} ReplayUnit;

typedef struct {
    Controller* n;
    int index;
    struct Ring* queue;
} ReplayThread;

typedef struct {
    const ReplayOp* op;
    const char* data;
} ReplayOutput;

typedef struct ReplayLaunch {
    GPtrArray* workers;
    GArray* outputs;
    int64_t senses, reads, read_bytes, dmas, dma_bytes;
} ReplayLaunch;

struct Replay {
    ReplayUnit units[EPIC_NUM_UNITS];
    GHashTable* launches;
    GHashTable* files;
    GPtrArray* extents;
    ReplayThread* threads;
    uint32_t repeats;
};

static const ReplayOp* ops_of(const ReplayWorker* worker) { return (const ReplayOp*)(worker + 1); }

static const char* data_of(const ReplayWorker* worker) {
    return (const char*)(ops_of(worker) + worker->num_ops);
}

static const ReplayWorker* next_worker(const ReplayWorker* worker) {
    return (const ReplayWorker*)(data_of(worker) + replay_data_span(worker->data_bytes));
}

static guint hash_launch(gconstpointer key) {
    const ReplayWorker* worker = key;
    return (worker->call * 31u + worker->node) * 8191u + worker->number;
}

static gboolean same_launch(gconstpointer a, gconstpointer b) {
    return !memcmp(a, b, offsetof(ReplayWorker, unit_id));
}

static guint hash_file(gconstpointer key) {
    uint64_t file = *(const uint64_t*)key;
    return (uint32_t)(file >> 32) * 2654435761u + (uint32_t)file;
}

static const char* load_layout(Controller* n, const char* trace, size_t size) {
    const ReplayHeader* header = (const ReplayHeader*)trace;
    bool batch = header->magic == REPLAY_BATCH_MAGIC;
    size_t prefix = batch ? sizeof(ReplayBatch) : sizeof(ReplayHeader);
    if ((!batch && header->magic != REPLAY_MAGIC) || size < prefix || header->layout_bytes > size - prefix)
        epic_die("invalid Epic replay header");
    if (header->channels != (uint32_t)n->ssd->sp.nchs ||
        header->dies_per_channel != (uint32_t)n->ssd->sp.luns_per_ch)
        epic_die("replay NAND geometry differs from the resource table");
    if (batch) {
        uint64_t repeats = ((const ReplayBatch*)trace)->repeats;
        if (!repeats || repeats > INT32_MAX)
            epic_die("invalid replay repeat count");
        n->replay->repeats = repeats;
    }
    const char* p = trace + prefix;
    const char* end = p + header->layout_bytes;
    n->replay->files = g_hash_table_new(hash_file, g_int64_equal);
    n->replay->extents = g_ptr_array_new();
    while (p < end) {
        const ReplayFile* record = (const ReplayFile*)p;
        if ((size_t)(end - p) < sizeof(*record) || !record->nr ||
            record->nr > UINT32_MAX - n->replay->extents->len ||
            record->nr > ((size_t)(end - p) - sizeof(*record)) / sizeof(SrEntryDesc))
            epic_die("invalid replay file extents");
        CsdObj* file = g_new0(CsdObj, 1);
        file->key = replay_file_key(record->call, record->param);
        file->nr = record->nr;
        file->file_size = record->file_size;
        file->buf = (char*)(record + 1);
        if (set_file_offset((1ull << 32) * FLASH_PAGE_BYTES, file) ||
            !g_hash_table_insert(n->replay->files, &file->key, file))
            epic_die("invalid replay file layout");
        file->first_extent = n->replay->extents->len;
        for (uint32_t i = 0; i < file->nr; i++)
            g_ptr_array_add(n->replay->extents, file);
        p += sizeof(*record) + record->nr * sizeof(SrEntryDesc);
    }
    return end;
}

static uint32_t recorded_call(const ProgramInstance* pi) {
    return pi->number / pi->n->replay->repeats;
}

const CsdObj* replay_layout(const ProgramInstance* pi, int param) {
    const struct Replay* replay = pi->n->replay;
    const CsdObj* live = pi->globals[param].object;
    if (!pi->n->replay)
        return live;
    uint64_t key = replay_file_key(recorded_call(pi), param);
    const CsdObj* file = g_hash_table_lookup(replay->files, &key);
    if (!file || file->file_size != live->file_size)
        epic_die("flash parameter %d of call %d differs from the recorded layout", param, pi->number);
    return file;
}

int64_t block_space_page(const Controller* n, epic_ppa_t phys) {
    if (n->replay)
        return (uint32_t)phys < n->replay->extents->len ? (int64_t)((uint64_t)phys >> 32) : -1;
    int64_t offset = phys - (epic_ppa_t)n->flash.data;
    if (offset < 0 || offset >= n->flash.size || offset % FLASH_PAGE_BYTES)
        return -1;
    return offset / FLASH_PAGE_BYTES;
}

const uint8_t* block_space_data(const ProgramInstance* pi, epic_ppa_t phys) {
    if (!pi->n->replay)
        return (const uint8_t*)phys;
    const GPtrArray* extents = pi->n->replay->extents;
    uint32_t id = (uint32_t)phys;
    if (id >= extents->len)
        epic_die("invalid replay extent %u", id);
    const CsdObj* layout = g_ptr_array_index(extents, id);
    uint32_t param = (uint32_t)layout->key;
    uint32_t index = id - layout->first_extent;
    const SrEntryDesc* extent = (const SrEntryDesc*)layout->buf + index;
    uint64_t page = ((uint64_t)phys >> 32) - extent->slba / FLASH_PAGE_BLOCKS;
    if (page >= extent->rpars.nlb / FLASH_PAGE_BLOCKS || layout->key >> 32 != recorded_call(pi) ||
        param >= (uint32_t)pi->desc->num_params || pi->desc->params[param].space != EPIC_MEMORY_FLASH)
        epic_die("invalid page for replay extent %u", id);
    uint64_t logical = layout->sr_offset[index] + page * FLASH_PAGE_BYTES;
    const CsdObj* file = pi->globals[param].object;
    if (logical >= file->file_size)
        epic_die("replay page lies outside the bound flash object");
    uint64_t run;
    uint64_t offset = file_run(file, logical, FLASH_PAGE_BYTES, &run, NULL);
    return (const uint8_t*)pi->n->flash.data + offset;
}

static ReplayLaunch* index_worker(ReplayLaunch* launch, const ReplayWorker* worker) {
    if (!worker->worker) {
        launch = g_new0(ReplayLaunch, 1);
        launch->workers = g_ptr_array_new();
        launch->outputs = g_array_new(false, false, sizeof(ReplayOutput));
    } else {
        if (!launch || worker->worker != (int)launch->workers->len)
            epic_die("out-of-order replay worker %d", worker->worker);
        const ReplayWorker* first = g_ptr_array_index(launch->workers, 0);
        if (!same_launch(worker, first) || worker->unit_id != first->unit_id ||
            worker->kernel_index != first->kernel_index)
            epic_die("inconsistent replay launch at worker %d", worker->worker);
    }
    g_ptr_array_add(launch->workers, (gpointer)worker);
    const char* data = data_of(worker);
    const char* end = data + worker->data_bytes;
    for (int i = 0; i < worker->num_ops; i++) {
        const ReplayOp* op = &ops_of(worker)[i];
        if (op->kind > REPLAY_DIM_SIZE || (op->kind == REPLAY_END) != (i == worker->num_ops - 1))
            epic_die("invalid replay op %d at index %d", op->kind, i);
        if (op->kind == REPLAY_SENSE) {
            launch->senses++;
        } else if (op->kind == REPLAY_READ) {
            launch->reads++;
            launch->read_bytes += op->bytes;
        } else if (op->kind == REPLAY_DMA_IN || op->kind == REPLAY_DMA_OUT) {
            launch->dmas++;
            launch->dma_bytes += op->bytes;
            if (op->kind == REPLAY_DMA_OUT) {
                if (op->bytes > end - data)
                    epic_die("replay worker %d has insufficient DMA output data", worker->worker);
                ReplayOutput output = { op, data };
                g_array_append_val(launch->outputs, output);
                data += op->bytes;
            }
        }
    }
    return launch;
}

void init_replay(Controller* n, const char* path) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    struct stat file;
    if (fd < 0 || fstat(fd, &file))
        epic_die("cannot open the trace %s", path);
    const char* trace = mmap(NULL, MAX(file.st_size, 1), PROT_READ, MAP_PRIVATE | MAP_POPULATE, fd, 0);
    if (trace == MAP_FAILED || file.st_size < (off_t)sizeof(ReplayHeader))
        epic_die("invalid Epic replay trace header in %s", path);
    close(fd);
    n->replay = g_new0(struct Replay, 1);
    n->replay->repeats = 1;
    const char* end = trace + file.st_size;
    n->replay->launches = g_hash_table_new(hash_launch, same_launch);
    ReplayLaunch* launch = NULL;
    const ReplayWorker* worker = (const ReplayWorker*)load_layout(n, trace, file.st_size);
    for (; (const char*)worker < end; worker = next_worker(worker)) {
        size_t left = end - (const char*)worker;
        if (left < sizeof(*worker) || worker->num_ops < 1 || worker->data_bytes < 0 ||
            (uint64_t)worker->data_bytes > left ||
            sizeof(*worker) + sizeof(ReplayOp) * worker->num_ops + replay_data_span(worker->data_bytes) > left)
            epic_die("invalid Epic replay worker in %s", path);
        launch = index_worker(launch, worker);
        if (!worker->worker && !g_hash_table_insert(n->replay->launches, (gpointer)worker, launch))
            epic_die("duplicate replay launch in %s", path);
    }
}

void add_replay_unit(Controller* n, epic_unit_id_t unit_id, int num_cores, ReplayTimes times) {
    ReplayCore* cores = aligned_alloc(_Alignof(ReplayCore), num_cores * sizeof(*cores));
    if (!cores)
        epic_die("cannot hold %d replayed cores", num_cores);
    memset(cores, 0, num_cores * sizeof(*cores));
    for (int i = 0; i < num_cores; i++) {
        cores[i].next_time = INT64_MAX;
        cores[i].senses = g_new0(EpicSenseQueue, n->ssd->sp.luns_per_ch);
    }
    n->replay->units[unit_id] = (ReplayUnit) {
        .num_cores = num_cores, .cores = cores, .times = times,
    };
    pthread_spin_init(&n->replay->units[unit_id].lock, PTHREAD_PROCESS_PRIVATE);
}

static void post_launch(KernelLaunch* launch) {
    const Controller* n = launch->pi->n;
    for (int i = 0; i < launch->workers; i++) {
        epic_ns_t idle = INT64_MAX;
        atomic_compare_exchange_strong(
            &n->replay->units[launch->unit_id].cores[i].next_time, &idle, launch->start_time);
    }
    for (int i = 0, threads = MIN(launch->workers, n->num_replay); i < threads; i++) {
        if (!ring_push(n->replay->threads[i].queue, launch))
            epic_die("the ring of replayed launches is full");
    }
}

void queue_replay(KernelLaunch* launch) {
    struct Replay* replay = launch->pi->n->replay;
    ReplayWorker key = { replay ? recorded_call(launch->pi) : 0, launch->node, launch->number, .num_ops = 0 };
    const ReplayLaunch* trace = replay ? g_hash_table_lookup(replay->launches, &key) : NULL;
    if (!trace)
        epic_die("the timed mode replays the kernels of unit %s, and no --trace states launch "
            "%d of node %d of call %d",
            unit_kind(launch->unit_id), launch->number, launch->node, launch->pi->number);
    const ReplayUnit* unit = &replay->units[launch->unit_id];
    if (launch->workers > unit->num_cores)
        epic_die("a launch of %d workers on unit %s, which has %d replayed cores",
            launch->workers, unit_kind(launch->unit_id), unit->num_cores);
    const ReplayWorker* first = g_ptr_array_index(trace->workers, 0);
    if (first->unit_id != launch->unit_id || first->kernel_index != launch->kernel_index ||
        launch->workers != (int)trace->workers->len)
        epic_die("kernel %d of unit %s with %d workers differs from the recorded launch",
            launch->kernel_index, unit_kind(launch->unit_id), launch->workers);
    launch->trace = trace;
    this_fiber()->outputs = data_of(first);
    this_fiber()->outputs_end = this_fiber()->outputs + first->data_bytes;
    post_launch(launch);
}

static char* slm_address(const KernelLaunch* launch, const ReplayOp* op) {
    return ((char* const*)launch->args)[op->word] + op->offset;
}

static struct ppa flash_page(const Controller* n, const KernelLaunch* launch, int channel, const ReplayOp* op) {
    epic_ppa_t phys = *(const epic_ppa_t*)slm_address(launch, op);
    int64_t page = block_space_page(n, phys);
    struct ppa ppa = get_maptbl_ent(n->ssd, page);
    if (page < 0 || ppa.ch != channel)
        epic_die("worker %d of kernel %d of unit %s reads physical page %#lx, which is no page "
            "of its channel", channel, launch->kernel_index, unit_kind(launch->unit_id), (long)phys);
    return ppa;
}

static void time_dma(Controller* n, const ReplayTimes* times, Ends* dmas, epic_ns_t now,
                     epic_ns_t time, epic_bytes_t bytes) {
    epic_ns_t start = epic_dma_begin(time, end_before_last(dmas, 0), times->engine);
    epic_ns_t slm_end = time_slm_dma(n, now, start, bytes);
    add_end(dmas, epic_dma_end(start, bytes, slm_end, times->local));
}

static epic_ns_t reserve_task_dma(Controller* n, ReplayUnit* unit, epic_ns_t* time, epic_bytes_t bytes) {
    pthread_spin_lock(&unit->lock);
    *time = issue_time(&unit->task_dmas, epic_engine_descriptors(unit->times.engine), *time);
    time_dma(n, &unit->times, &unit->task_dmas, *time, *time, bytes);
    epic_ns_t end = end_before_last(&unit->task_dmas, 0);
    pthread_spin_unlock(&unit->lock);
    return end;
}

epic_ns_t issue_end(const Ends* ends, int64_t token) {
    if (token == 0)
        return 0;
    if (token < 0 || token > ends->num || ends->num - token >= MAX_PENDING)
        epic_die("a wait names transfer %ld of an issuer that has started %ld; at most %d may "
            "follow the one waited for", (long)token, (long)ends->num, MAX_PENDING);
    return ends->ends[(token - 1) % MAX_PENDING];
}

int64_t replay_task_dma(Fiber* fiber, epic_unit_id_t unit_id, char* slm, epic_bytes_t bytes) {
    Controller* n = fiber->pi->n;
    if (!n->replay || !n->replay->units[unit_id].num_cores)
        epic_die("a task starts a DMA of unit %s, which is not replayed", unit_kind(unit_id));
    if (n->replay->units[unit_id].num_cores != 1)
        epic_die("a task starts a DMA of unit %s, which has %d cores, each with its own "
            "transfer engine", unit_kind(unit_id), n->replay->units[unit_id].num_cores);
    epic_ns_t issue = mark_free(this_context());
    int64_t token = add_end(&fiber->dmas, reserve_task_dma(n, &n->replay->units[unit_id], &issue, bytes));
    spin_until(issue);
    if (slm) {
        if (bytes > fiber->outputs_end - fiber->outputs)
            epic_die("a task moves more bytes out of unit %s than the trace holds", unit_kind(unit_id));
        if (!replay_staging(slm))
            memcpy(slm, fiber->outputs, bytes);
        fiber->outputs += bytes;
    }
    return token;
}

static void push_launch(ReplayCore* core, KernelLaunch* launch) {
    if (core->num_launches - core->num_ended == MAX_LAUNCHES)
        epic_die("more than %d launches wait for one core of unit %s", MAX_LAUNCHES, unit_kind(launch->unit_id));
    core->launches[core->num_launches++ % MAX_LAUNCHES] = launch;
}

static KernelLaunch* running_launch(const ReplayCore* core) {
    return core->num_ended == core->num_launches ? NULL : core->launches[core->num_ended % MAX_LAUNCHES];
}

static void end_worker(ReplayCore* core) {
    KernelLaunch* launch = running_launch(core);
    core->num_ended++;
    core->op = NULL;
    epic_ns_t end = launch->end_time;
    while (end < core->time && !atomic_compare_exchange_weak(&launch->end_time, &end, core->time)) {
    }
    add_deadlines(launch->pi, &core->deadlines);
    core->deadlines = (DeadlineStats) { 0 };
    if (atomic_fetch_sub(&launch->workers_left, 1) == 1)
        launch->done = true;
}

static bool is_dma(const ReplayOp* op) {
    return op->kind == REPLAY_DMA_ARGS || op->kind == REPLAY_DMA_IN || op->kind == REPLAY_DMA_OUT;
}

static epic_ns_t next_start(const ReplayTimes* times, const ReplayCore* core) {
    const ReplayOp* op = core->op;
    epic_ns_t time = core->time + op->compute_ns;
    if (!is_dma(op))
        return time;
    return issue_time(&core->dmas, epic_engine_descriptors(times->engine), time);
}

static void send_senses(Controller* n, EpicSenseQueue* queue, struct ppa page, epic_ns_t time) {
    while (epic_next_sense(queue, n->ssd->sp.die_pages, &page.pg)) {
        ssd_sense(n->ssd, page, time);
    }
}

static void run_op(Controller* n, const ReplayTimes* times, ReplayCore* core, int index, epic_ns_t now) {
    const ReplayOp* op = core->op++;
    const KernelLaunch* launch = running_launch(core);
    struct ppa page;
    EpicSenseQueue* queue;
    switch (op->kind) {
        case REPLAY_SENSE:
            page = flash_page(n, launch, index, op);
            queue = &core->senses[page.lun];
            if (!epic_queue_sense(queue, page.pg))
                epic_die("a worker holds more than %d unread senses of one die", EPIC_SENSE_QUEUE_PAGES);
            send_senses(n, queue, page, core->time);
            break;
        case REPLAY_READ:
            page = flash_page(n, launch, index, op);
            add_end(&core->reads, epic_read_end(ssd_transfer(n->ssd, page, op->bytes, core->time).start,
                                                op->bytes, n->ssd->sp.bus, times->local));
            queue = &core->senses[page.lun];
            epic_dequeue_page(queue, page.pg, n->ssd->sp.die_pages);
            send_senses(n, queue, page, core->time);
            break;
        case REPLAY_WAIT_READ:
            core->time = epic_max_time(core->time, end_before_last(&core->reads, op->offset));
            break;
        case REPLAY_DMA_ARGS:
        case REPLAY_DMA_IN:
        case REPLAY_DMA_OUT:
            time_dma(n, times, &core->dmas, now, core->time, op->bytes);
            break;
        case REPLAY_WAIT_DMA:
            core->time = epic_max_time(core->time, end_before_last(&core->dmas, op->offset));
            break;
        case REPLAY_END:
            end_worker(core);
            break;
        case REPLAY_DIM_SIZE:
            break;
        default:
            epic_die("the trace contains an op of kind %d, which this runtime version does not "
                "replay", op->kind);
    }
}

static epic_ns_t last_dma_start(const Controller* n) {
    epic_ns_t first = INT64_MAX - DMA_WINDOW_NS;
    for (int d = 0; d < EPIC_NUM_UNITS; d++) {
        const ReplayUnit* unit = &n->replay->units[d];
        for (int i = 0; i < unit->num_cores; i++) {
            epic_ns_t time = atomic_load_explicit(&unit->cores[i].next_time, memory_order_acquire);
            first = MIN(first, time);
        }
    }
    return first + DMA_WINDOW_NS;
}

static bool step_core(Controller* n, const ReplayTimes* times, ReplayCore* core, int index,
                      epic_ns_t now, epic_ns_t* dma_limit) {
    KernelLaunch* launch = running_launch(core);
    if (!launch)
        return false;
    epic_ns_t start;
    if (!core->op) {
        core->op = ops_of(g_ptr_array_index(launch->trace->workers, index));
        for (int i = 0; i < n->ssd->sp.luns_per_ch; i++) {
            core->senses[i].num = core->senses[i].num_sent = 0;
        }
        core->time = MAX(core->time, launch->start_time);
        start = next_start(times, core);
        atomic_store_explicit(&core->next_time, start, memory_order_release);
    } else {
        start = atomic_load_explicit(&core->next_time, memory_order_relaxed);
    }
    bool advanced = false;
    if (launch->pi->ended)
        end_worker(core);
    while (core->op && start <= now + (advanced ? REPLAY_AHEAD_NS : REPLAY_LOW_NS)) {
        if (start > now && is_dma(core->op)) {
            if (!*dma_limit)
                *dma_limit = last_dma_start(n);
            if (start > *dma_limit)
                break;
        }
        if (!advanced)
            count_deadline(&core->deadlines, now - start);
        advanced = true;
        core->time = start;
        run_op(n, times, core, index, now);
        if (core->op)
            start = next_start(times, core);
    }
    if (!core->op) {
        const KernelLaunch* next = running_launch(core);
        start = next ? MAX(core->time, next->start_time) : INT64_MAX;
    } else if (!advanced) {
        return false;
    }
    atomic_store_explicit(&core->next_time, start, memory_order_release);
    return true;
}

static void step_thread(const ReplayThread* thread) {
    Controller* n = thread->n;
    KernelLaunch* launch;
    while ((launch = ring_pop(thread->queue))) {
        ReplayCore* cores = n->replay->units[launch->unit_id].cores;
        for (int i = thread->index; i < launch->workers; i += n->num_replay) {
            push_launch(&cores[i], launch);
        }
    }
    epic_ns_t now = monotonic_ns();
    // Share the first DMA window only within this sweep. A newly queued launch can move it earlier.
    epic_ns_t dma_limit = 0;
    for (int d = 0; d < EPIC_NUM_UNITS; d++) {
        const ReplayUnit* unit = &n->replay->units[d];
        for (int i = thread->index; i < unit->num_cores; i += n->num_replay) {
            if (step_core(n, &unit->times, &unit->cores[i], i, now, &dma_limit))
                now = monotonic_ns();
        }
    }
}

static void* replay_thread(void* arg) {
    const ReplayThread* thread = arg;
    while (true) {
        if (thread->n->running_calls)
            step_thread(thread);
        __builtin_ia32_pause();
    }
    return NULL;
}

static void init_replay_threads(Controller* n) {
    n->replay->threads = g_new(ReplayThread, n->num_replay);
    for (int i = 0; i < n->num_replay; i++) {
        n->replay->threads[i] = (ReplayThread) {
            n, i, ring_create(EPIC_QUEUE_SIZE),
        };
    }
}

void start_replay(Controller* n, const pthread_attr_t* attrs) {
    init_replay_threads(n);
    for (int i = 0; i < n->num_replay; i++) {
        start_timed_thread(attrs, "epic-replay", replay_thread, &n->replay->threads[i]);
    }
}

void write_replayed_outputs(KernelLaunch* launch) {
    const ReplayLaunch* trace = launch->trace;
    ProgCallStats* stats = &launch->pi->stats;
    stats->ppn_senses += trace->senses;
    stats->ppn_reads += trace->reads;
    stats->ppn_read_bytes += trace->read_bytes;
    stats->dma_starts += trace->dmas;
    stats->dma_bytes += trace->dma_bytes;
    for (guint i = 0; i < trace->outputs->len; i++) {
        const ReplayOutput* output = &g_array_index(trace->outputs, ReplayOutput, i);
        char* dst = slm_address(launch, output->op);
        if (!replay_staging(dst))
            memcpy(dst, output->data, output->op->bytes);
    }
}
