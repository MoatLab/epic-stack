// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#define _GNU_SOURCE
#include <sanitizer/asan_interface.h>
#include <sched.h>

#include "resources.h"
#include "replay.h"
#include "scheduler.h"
#include "timing.h"
#include "epic_die.h"
#include "controller.h"
#include "commands.h"
#include "epic_hash.h"

#define FIBER_STACK_BYTES ((size_t)8 << 20)

static __thread RtContext* thread_context;

RtContext* this_context(void) { return thread_context; }

void init_rt_rings(Controller* n) {
    n->rt_round_robin = 0;
    n->poller_to_rt = g_new0(struct Ring*, n->num_rt);
    for (int i = 0; i < n->num_rt; i++) {
        n->poller_to_rt[i] = ring_create(EPIC_QUEUE_SIZE);
    }
    n->worker_queue = ring_create(EPIC_QUEUE_SIZE);
    n->rt_to_poller = ring_create(EPIC_QUEUE_SIZE);
}

RtContext* init_runtime_context(Controller* n, int rt_id, const uint64_t* seed) {
    RtContext* rt_ctx = g_new0(RtContext, 1);
    rt_ctx->n = n;
    rt_ctx->id = rt_id;
    TAILQ_INIT(&rt_ctx->stack_list);
    TAILQ_INIT(&rt_ctx->fibers);
    TAILQ_INIT(&rt_ctx->idle_tasks);
    rt_ctx->seeded = seed != NULL;
    rt_ctx->choices = seed ? *seed : 0;
    aco_thread_init(NULL);
    rt_ctx->rt_co = aco_create(NULL, NULL, 0, NULL, NULL);
    thread_context = rt_ctx;
    return rt_ctx;
}

static StackSlot* take_stack(RtContext* rt_ctx) {
    StackSlot* slot = TAILQ_FIRST(&rt_ctx->stack_list);
    if (slot) {
        TAILQ_REMOVE(&rt_ctx->stack_list, slot, entry);
    } else {
        slot = g_new0(StackSlot, 1);
        slot->stack = aco_share_stack_new(FIBER_STACK_BYTES);
    }
    ASAN_UNPOISON_MEMORY_REGION(slot->stack->ptr, slot->stack->sz);
    return slot;
}

static void check_task_end(Fiber* fiber) {
    ProgramInstance* pi = fiber->pi;
    EpicFtlTask* task;
    TAILQ_FOREACH(task, &pi->reads, entry) {
        if (task->issuer == fiber)
            epic_die("a task returned with an epic_flash_read into %p no epic_flash_wait "
                "completed", task->buf);
    }
}

static void fiber_main(void) {
    Fiber* fiber = this_fiber();
    fiber->fn((intptr_t)fiber->pi);
    check_task_end(fiber);
    fiber->done = true;
    if (fiber->pi->n->timed)
        mark_free(this_context());
    aco_exit();
}

void yield_once(void) {
    if (this_fiber()->pi->n->timed)
        mark_free(this_context());
    aco_yield();
}

void suspend_for(Wait wait, bool already_free) {
    Fiber* self = this_fiber();
    self->wait = wait;
    if (already_free)
        aco_yield();
    else
        yield_once();
    self->wait.kind = WAIT_NONE;
}

void start_fiber(RtContext* rt_ctx, ProgramInstance* pi, Fiber* fiber, EpicNodeFunc fn, int node) {
    *fiber = (Fiber) {
        .pi = pi,
        .fn = fn,
        .node = node,
        .stack = take_stack(rt_ctx),
    };
    fiber->co = aco_create(rt_ctx->rt_co, fiber->stack->stack, 0, fiber_main, fiber);
    TAILQ_INSERT_TAIL(&rt_ctx->fibers, fiber, entry);
}

static void remove_fiber(RtContext* rt_ctx, Fiber* fiber) {
    if (!fiber->stack)
        return;
    aco_destroy(fiber->co);
    TAILQ_INSERT_TAIL(&rt_ctx->stack_list, fiber->stack, entry);
    TAILQ_REMOVE(&rt_ctx->fibers, fiber, entry);
}

static void accept_new_pis(RtContext* rt_ctx) {
    ProgramInstance* pi;
    while ((pi = ring_pop(rt_ctx->n->poller_to_rt[rt_ctx->id]))) {
        if (rt_ctx->n->timed)
            pi->start_time = monotonic_ns();
        start_fiber(rt_ctx, pi, &pi->exec, rt_ctx->n->timed ? timed_exec : pi->desc->exec, -1);
    }
}

void run_worker(RtContext* rt_ctx, EpicKernelFunc entry, ProgramInstance* pi, intptr_t worker, void* args) {
    jmp_buf worker_exit;
    rt_ctx->worker_exit = &worker_exit;
    rt_ctx->worker_reads.num = rt_ctx->worker_dmas.num = 0;
    if (!setjmp(worker_exit))
        entry((intptr_t)pi, worker, args);
    rt_ctx->worker_exit = NULL;
}

static void release_workers(KernelLaunch* launch) {
    launch->start_time = monotonic_ns();
    for (int worker = 0, workers = launch->workers; worker < workers; worker++) {
        if (!ring_push(launch->pi->n->worker_queue, launch))
            epic_die("the ring of workers is full");
    }
}

void queue_launch(KernelLaunch* launch) {
    ProgramInstance* pi = launch->pi;
    pthread_spin_lock(&pi->lock);
    bool first = TAILQ_EMPTY(&pi->launch_queue);
    TAILQ_INSERT_TAIL(&pi->launch_queue, launch, entry_in_queue);
    pthread_spin_unlock(&pi->lock);
    if (first)
        release_workers(launch);
}

static void end_launch(KernelLaunch* launch) {
    ProgramInstance* pi = launch->pi;
    launch->end_time = monotonic_ns();
    pthread_spin_lock(&pi->lock);
    TAILQ_REMOVE(&pi->launch_queue, launch, entry_in_queue);
    KernelLaunch* next = TAILQ_FIRST(&pi->launch_queue);
    pthread_spin_unlock(&pi->lock);
    launch->done = true;
    if (next)
        release_workers(next);
}

static bool run_queued_worker(RtContext* rt_ctx) {
    KernelLaunch* launch;
    if (!(launch = ring_pop(rt_ctx->n->worker_queue)))
        return false;
    int worker = atomic_fetch_add(&launch->next_worker, 1);
    if (!launch->pi->ended) {
        record_deadline(rt_ctx, launch->pi, launch->start_time);
        run_worker(rt_ctx, launch->entry, launch->pi, worker, launch->args);
        mark_free(rt_ctx);
    }
    if (atomic_fetch_sub(&launch->workers_left, 1) == 1)
        end_launch(launch);
    return true;
}

static void drain_workers(RtContext* rt_ctx, ProgramInstance* pi) {
    for (int i = 0; i < pi->desc->kernel_queue_depth; i++) {
        while (pi->launches[i].handle && !pi->launches[i].done) {
            if (!run_queued_worker(rt_ctx))
                __builtin_ia32_pause();
        }
    }
}

static void pi_post_process(RtContext* rt_ctx, ProgramInstance* pi) {
    drain_workers(rt_ctx, pi);
    epic_ns_t end_time = rt_ctx->n->timed ? monotonic_ns() : 0;
    remove_fiber(rt_ctx, &pi->exec);
    for (int i = 0; i < pi->desc->num_nodes; i++) {
        remove_fiber(rt_ctx, &pi->nodes[i]);
    }
    TAILQ_CONCAT(&rt_ctx->idle_tasks, &pi->reads, entry);

    if (!pi->ended && g_hash_table_size(pi->blocks))
        epic_die("program '%s' returned holding %u block(s) from epic_alloc; the compiler emits "
            "an epic_release for every allocation", pi->desc->program,
            g_hash_table_size(pi->blocks));
    for (int i = 0; !pi->ended && i < pi->desc->kernel_queue_depth; i++) {
        if (pi->launches[i].handle)
            epic_die("program '%s' returned with a launch no epic_await_kernel completed", pi->desc->program);
    }

    for (int i = 0; i < pi->desc->num_params; i++) {
        CsdObj* global = pi->globals[i].object;
        if (!global)
            continue;
        if (global->holder == pi) {
            if (!pi->ended)
                epic_die("program '%s' returned holding the mutex of key %lu; every epic.lock is "
                    "released by an epic.unlock of the same call", pi->desc->program, global->key);
            global->holder = NULL;
        }
        EpicParamDesc param = pi->desc->params[i];
        if (param.result) {
            if (pi->ended)
                free_content(global);
            global->consume_on_read = param.temporary;
            global->state = pi->ended ? Obj_Failed : Obj_Ready;
        }
        release_object(global, param.temporary && (!param.result || pi->ended));
        pi->globals[i].object = NULL;
    }
    if (rt_ctx->n->timed) {
        pi->end_time = end_time;
        pi->end_cpu = sched_getcpu();
    }
    if (!ring_push(rt_ctx->n->rt_to_poller, pi))
        epic_die("the ring of ended calls is full");
}

static bool is_runnable(const Fiber* fiber, epic_ns_t now) {
    const Wait* wait = &fiber->wait;
    if (fiber->done)
        return false;
    switch (wait->kind) {
        case WAIT_NONE:
            return true;
        case WAIT_NODE:
            return fiber->pi->nodes[wait->node].done;
        case WAIT_MUTEX:
            return wait->object->holder == NULL;
        case WAIT_OBJECT:
            return wait->object->state != Obj_Not_Ready;
        case WAIT_LAUNCH:
            return wait->launch->done && wait->launch->end_time <= now;
        case WAIT_TIME:
            return wait->time <= now;
    }
    __builtin_unreachable();
}

static void report_deadlock(const RtContext* rt_ctx) {
    const Fiber* fiber;
    TAILQ_FOREACH(fiber, &rt_ctx->fibers, entry) {
        const Wait* wait = &fiber->wait;
        if (fiber->done)
            continue;
        fprintf(stderr, "epic runtime: node %d of instance %p waits for ", fiber->node, fiber->pi);
        switch (wait->kind) {
            case WAIT_NONE:
                fprintf(stderr, "nothing\n");
                break;
            case WAIT_NODE:
                fprintf(stderr, "node %d to return\n", wait->node);
                break;
            case WAIT_MUTEX:
                fprintf(stderr, "the mutex of key %lu, held by instance %p\n", wait->object->key,
                    wait->object->holder);
                break;
            case WAIT_OBJECT:
                fprintf(stderr, "the call producing key %lu to end\n", wait->object->key);
                break;
            case WAIT_LAUNCH:
                fprintf(stderr, "kernel %d of unit %s to end\n", wait->launch->kernel_index,
                    unit_kind(wait->launch->unit_id));
                break;
            case WAIT_TIME:
                fprintf(stderr, "time %ld\n", wait->time);
                break;
        }
    }
    epic_die("every unfinished fiber waits for another, so none can run");
}

static Fiber* choose_fiber(RtContext* rt_ctx) {
    epic_ns_t now = rt_ctx->n->timed ? monotonic_ns() : 0;
    uint64_t ready = 0;
    Fiber* fiber;
    TAILQ_FOREACH(fiber, &rt_ctx->fibers, entry) {
        if (!is_runnable(fiber, now))
            continue;
        if (!rt_ctx->seeded)
            return fiber;
        ready++;
    }
    if (!ready) {
        if (rt_ctx->n->timed)
            return NULL;
        report_deadlock(rt_ctx);
    }
    uint64_t pick = epic_splitmix64(rt_ctx->choices++) % ready;
    fiber = TAILQ_FIRST(&rt_ctx->fibers);
    while (!is_runnable(fiber, now) || pick--) {
        fiber = TAILQ_NEXT(fiber, entry);
    }
    return fiber;
}

bool rt_step(RtContext* rt_ctx) {
    accept_new_pis(rt_ctx);
    if (TAILQ_EMPTY(&rt_ctx->fibers))
        return false;
    Fiber* fiber = choose_fiber(rt_ctx);
    if (!fiber)
        return false;
    ProgramInstance* pi = fiber->pi;
    if (rt_ctx->n->timed) {
        const Wait* wait = &fiber->wait;
        epic_ns_t due = wait->kind == WAIT_LAUNCH ? wait->launch->end_time
            : wait->kind == WAIT_TIME ? wait->time : 0;
        if (due)
            record_deadline(rt_ctx, pi, due);
    }
    if (!pi->ended)
        aco_resume(fiber->co);
    if (pi->ended || pi->exec.done)
        pi_post_process(rt_ctx, pi);
    return true;
}

static void* rt_thread(void* arg) {
    Controller* n = arg;
    static atomic_int started;
    RtContext* rt_ctx = init_runtime_context(n, atomic_fetch_add(&started, 1), NULL);
    while (true) {
        if (!n->running_calls || (!rt_step(rt_ctx) && !run_queued_worker(rt_ctx)))
            __builtin_ia32_pause();
    }
    return NULL;
}

void init_rt_threads(Controller* n) {
    pthread_attr_t arm, replay;
    pthread_attr_init(&arm);
    if (n->replay) {
        pthread_attr_init(&replay);
        split_cores(n, &arm, &replay);
        start_replay(n, &replay);
        pthread_attr_destroy(&replay);
    }
    for (int i = 0; i < n->num_rt; i++)
        start_timed_thread(&arm, "epic-arm", rt_thread, n);
    pthread_attr_destroy(&arm);
}
