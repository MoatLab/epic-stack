// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "host/host.h"
#include "recorder.h"
#include "replay.h"
#include "scheduler.h"
#include "epic_die.h"
#include "epic_kernel_abi.h"
#include "file_io.h"
#include "controller.h"

typedef bool (*EvaluateGraph)(int kernel, const void *const *operands, int count);

static struct Capture {
  TraceRecorder hooks;
  EvaluateGraph evaluate;
  const char *directory;
  FILE *recording, *layout;
  GHashTable *graphs_by_fiber;
  int64_t launches;
  bool flash_written;
} capture;

static const EpicKernelLayout *kernel_layout(const KernelLaunch *launch) {
  return &launch->pi->desc->kernels[launch->unit_id].layouts[launch->kernel_index];
}

static bool block_holds(Block block, intptr_t address) {
  return (uintptr_t)address - (uintptr_t)block.base < block.bytes;
}

static gboolean contains_address(gpointer key, gpointer value, gpointer address) {
  (void)key;
  return block_holds(*(Block *)value, (intptr_t)address);
}

static Block buffer_at(ProgramInstance *pi, int64_t addr) {
  const Block *block = g_hash_table_find(pi->blocks, contains_address, (void *)addr);
  if (block)
    return *block;
  for (int i = 0; i < pi->desc->num_params; i++) {
    if (pi->globals[i].object == NULL || pi->desc->params[i].space == EPIC_MEMORY_FLASH)
      continue;
    const CsdObj *object = pi->globals[i].object;
    Block global = {object->buf, object->buf_num_bytes, object->space};
    if (block_holds(global, addr))
      return global;
  }
  Block data = {(char *)pi->data, pi->desc->data_bytes, EPIC_MEMORY_SLM};
  return block_holds(data, addr) ? data : (Block){NULL};
}

static FILE *dump_open(const char *name, const char *mode) {
  g_autofree char *path = g_build_filename(capture.directory, name, NULL);
  FILE *file = fopen(path, mode);
  if (file == NULL)
    epic_die("cannot open %s", path);
  return file;
}

static void dump_close(FILE *file) {
  int failed = ferror(file);
  if (fclose(file) != 0 || failed)
    epic_die("cannot write a launch dump or recording");
}

typedef struct {
  Block block;
  uint16_t word;
  int64_t offset;
} Operand;

typedef struct {
  ReplayWorker header;
  GArray *ops;
  GByteArray *data;
} Recording;

static struct {
  const KernelLaunch *launch;
  Operand *buffers;
  int count;
  FILE *dump;
  Recording *record;
  GArray *copies;
  int64_t num_reads;
  int64_t num_dmas;
} worker_state;

static void collect_buffers(const KernelLaunch *launch) {
  const EpicKernelLayout *layout = kernel_layout(launch);
  if (launch->args_bytes != layout->record_bytes)
    epic_die("argument record size differs from the layout of %s", layout->symbol);
  Operand *buffers = g_new(Operand, layout->num_operands + 1);
  buffers[0] = (Operand){.block = {.base = (char *)launch->args, .bytes = launch->args_bytes}};
  worker_state.buffers = buffers;
  worker_state.count = 1;
  for (int32_t i = 0; i < layout->num_operands; i++) {
    const EpicRecordOperand *operand = &layout->operands[i];
    if (operand->kind != EPIC_OPERAND_MEMREF || operand->flash)
      continue;
    int32_t word = operand->word + EPIC_MEMREF_ALIGNED_WORD;
    int64_t aligned = ((const int64_t *)launch->args)[word];
    int j = 1;
    while (j < worker_state.count && !block_holds(buffers[j].block, aligned))
      j++;
    if (j < worker_state.count)
      continue;
    Block block = buffer_at(launch->pi, aligned);
    if (!block.base)
      epic_die("operand %d of kernel %s points outside SLM", i, layout->symbol);
    buffers[worker_state.count++] = (Operand){block, word, (intptr_t)block.base - aligned};
  }
}

static void snapshot(void) {
  for (int i = 0; i < worker_state.count; i++) {
    Block block = worker_state.buffers[i].block;
    fwrite(block.base, 1, block.bytes, worker_state.dump);
  }
}

static void start_dump(const KernelLaunch *launch, int64_t worker) {
  const Controller *controller = launch->pi->n;
  const void *flash = controller->flash.data;
  if (controller->grouping != ROTATE && controller->grouping != SHUFFLE)
    epic_die("NFP dumps require rotate or channel page grouping");
  if (!capture.flash_written) {
    FILE *image = dump_open("flash.img", "wb");
    fwrite(flash, 1, epic_host_flash_bytes(), image);
    dump_close(image);
    capture.flash_written = true;
  }
  char name[64];
  snprintf(name, sizeof name, "launch-%lld.bin", (long long)capture.launches - 1);
  FILE *file = worker_state.dump = dump_open(name, "wb");
  fprintf(file, "{\"kernel_index\":%d,\"worker\":%lld,"
                "\"ppa_base\":%llu,\"mapping\":\"%s\",\"blocks\":[",
          launch->kernel_index, (long long)worker,
          (unsigned long long)(uintptr_t)flash, controller->grouping == ROTATE ? "rotate" : "channel");
  for (int i = 0; i < worker_state.count; i++) {
    Block block = worker_state.buffers[i].block;
    fprintf(file, "%s[%llu,%zu]", i ? "," : "", (unsigned long long)(uintptr_t)block.base, block.bytes);
  }
  fputs("]}\n", file);
  snapshot();
}

enum { ARGS_SITE = -1, ARGS_WAIT_SITE = -2, END_SITE = -3 };

static bool locate(const Operand *ranges, guint count, const void *address, ReplayOp *op) {
  for (guint i = count; i-- > 0;) {
    const Operand *range = &ranges[i];
    if (block_holds(range->block, (intptr_t)address)) {
      op->word = range->word;
      op->offset = range->offset + ((intptr_t)address - (intptr_t)range->block.base);
      return true;
    }
  }
  return false;
}

static void worker_op(enum ReplayKind kind, const void *site, const void *from,
                      const void *to, int64_t bytes_or_token) {
  if (worker_state.launch == NULL)
    return;
  ReplayOp op = {.kind = kind, .bytes = (uint32_t)bytes_or_token,
                 .site = (int32_t)((intptr_t)site -
                                   (intptr_t)worker_state.launch->entry)};
  GArray *copies = worker_state.copies;
  switch (kind) {
  case REPLAY_READ:
    worker_state.num_reads++;
  // fallthrough
  case REPLAY_SENSE:
    if (!locate((const Operand *)copies->data, copies->len, from, &op))
      epic_die("no DMA supplied page address at %p", from);
    break;
  case REPLAY_WAIT_READ:
    op.bytes = 0;
    op.offset = worker_state.num_reads - bytes_or_token;
    break;
  case REPLAY_DMA_IN:
  case REPLAY_DMA_OUT: {
    int64_t bytes = bytes_or_token;
    const Operand *buffers = worker_state.buffers + 1;
    guint count = worker_state.count - 1;
    if (!locate(buffers, count, kind == REPLAY_DMA_OUT ? to : from, &op))
      epic_die("DMA's SLM address belongs to no kernel operand");
    if (kind == REPLAY_DMA_OUT) {
      g_byte_array_append(worker_state.record->data, from, (guint)bytes);
    } else {
      Operand copy = {{.base = (char *)to, .bytes = bytes}, op.word, op.offset};
      g_array_append_val(copies, copy);
    }
    worker_state.num_dmas++;
    break;
  }
  case REPLAY_WAIT_DMA:
    op.bytes = 0;
    op.offset = worker_state.num_dmas - 1 - bytes_or_token;
    break;
  default:
    break;
  }
  g_array_append_val(worker_state.record->ops, op);
}

static Recording *new_recording(const KernelLaunch *launch, int64_t worker) {
  Recording *record = g_new(Recording, 1);
  record->header = (ReplayWorker){.call = launch->pi->number, .node = launch->node,
                                  .number = launch->number, .unit_id = launch->unit_id,
                                  .kernel_index = launch->kernel_index, .worker = (int32_t)worker,
                                  .dump = (int32_t)capture.launches - 1};
  record->ops = g_array_new(FALSE, FALSE, sizeof(ReplayOp));
  record->data = g_byte_array_new();
  return record;
}

static void start_recording(const KernelLaunch *launch, int64_t worker) {
  worker_state.launch = launch;
  worker_state.record = new_recording(launch, worker);
  worker_state.copies = g_array_new(FALSE, FALSE, sizeof(Operand));
  worker_state.num_reads = 0;
  worker_state.num_dmas = 1;
  ReplayOp start[] = {{.kind = REPLAY_DMA_ARGS, .site = ARGS_SITE,
                       .bytes = (uint32_t)launch->args_bytes},
                      {.kind = REPLAY_WAIT_DMA, .site = ARGS_WAIT_SITE}};
  g_array_append_vals(worker_state.record->ops, start, 2);
}

static void write_worker(gpointer entry) {
  Recording *record = entry;
  GArray *ops = record->ops;
  GByteArray *data = record->data;
  static const char padding[REPLAY_DATA_ALIGN];
  ReplayOp end = {.kind = REPLAY_END, .site = END_SITE};
  g_array_append_val(ops, end);
  record->header.num_ops = (int32_t)ops->len;
  record->header.data_bytes = data->len;
  fwrite(&record->header, sizeof record->header, 1, capture.recording);
  fwrite(ops->data, sizeof(ReplayOp), ops->len, capture.recording);
  fwrite(data->data, 1, data->len, capture.recording);
  fwrite(padding, 1, replay_data_span(data->len) - data->len, capture.recording);
  g_array_free(ops, TRUE);
  g_byte_array_free(data, TRUE);
  g_free(record);
}

static void run_graph(const KernelLaunch *launch) {
  const EpicKernelLayout *layout = kernel_layout(launch);
  if (launch->workers != 1)
    epic_die("graph %s is launched on %d workers; a graph's outputs are "
             "recorded for one", layout->symbol, launch->workers);
  const epic_record_word_t *args = launch->args;
  const void *operands[layout->num_operands];
  Recording *graph = capture.recording ? new_recording(launch, 0) : NULL;
  for (int32_t i = 0; i < layout->num_operands; i++) {
    int32_t word = layout->operands[i].word;
    operands[i] = &args[word];
    if (!graph || layout->operands[i].kind != EPIC_OPERAND_INDEX)
      continue;
    ReplayOp dim_size = {.kind = REPLAY_DIM_SIZE, .word = (uint16_t)word,
                         .offset = args[word]};
    g_array_append_val(graph->ops, dim_size);
  }
  if (!capture.evaluate || !capture.evaluate(launch->kernel_index, operands, layout->num_operands))
    epic_die("cannot capture.evaluate graph %s", layout->symbol);
  if (graph)
    g_hash_table_replace(capture.graphs_by_fiber, &launch->pi->nodes[launch->node], graph);
}

static void task_dma_out(const Fiber *fiber, const char *slm, int64_t bytes) {
  Recording *graph = g_hash_table_lookup(capture.graphs_by_fiber, fiber);
  if (graph == NULL)
    epic_die("a task moves %lld bytes out of a unit that ran no graph of it", (long long)bytes);
  g_byte_array_append(graph->data, (const guint8 *)slm, (guint)bytes);
}

static void record_launch(const KernelLaunch *launch) {
  if (launch->unit_id == EPIC_UNIT_NPU) {
    capture.launches++;
    run_graph(launch);
    return;
  }
  if (!launch->entry)
    epic_die("no host code for kernel %s", kernel_layout(launch)->symbol);
  if (capture.recording || capture.directory)
    collect_buffers(launch);
  for (int worker = 0; worker < launch->workers; worker++) {
    capture.launches++;
    if (capture.directory)
      start_dump(launch, worker);
    if (capture.recording)
      start_recording(launch, worker);
    run_worker(this_context(), launch->entry, launch->pi, worker, launch->args);
    if (capture.recording) {
      write_worker(worker_state.record);
      g_array_free(worker_state.copies, TRUE);
      worker_state.launch = NULL;
    }
    if (capture.directory) {
      snapshot();
      dump_close(worker_state.dump);
    }
  }
  g_clear_pointer(&worker_state.buffers, g_free);
}

static void record_file(const ProgramInstance *pi, int param, const CsdObj *file) {
  ReplayFile header = {param, pi->number, file->file_size, file->nr};
  fwrite(&header, sizeof header, 1, capture.layout);
  fwrite(file->buf, sizeof(SrEntryDesc), file->nr, capture.layout);
}

void epic_launch_dump_begin(EvaluateGraph callback) {
  capture = (struct Capture){.hooks = {.launch = record_launch, .worker_op = worker_op},
                             .evaluate = callback, .directory = getenv("EPIC_LAUNCH_DUMP")};
  const char *record_path = getenv("EPIC_LAUNCH_RECORD");
  if (record_path) {
    capture.recording = fopen(record_path, "wb");
    if (!capture.recording)
      epic_die("cannot open %s", record_path);
    g_autofree char *path = g_strconcat(record_path, ".layout", NULL);
    capture.layout = fopen(path, "wb");
    if (!capture.layout)
      epic_die("cannot open %s", path);
    capture.hooks.file = record_file;
    capture.hooks.task_dma_out = task_dma_out;
    capture.graphs_by_fiber = g_hash_table_new_full(g_direct_hash, g_direct_equal, NULL, write_worker);
  }
  trace_recorder = &capture.hooks;
}

void epic_launch_dump_end(void) {
  trace_recorder = NULL;
  if (capture.recording) {
    g_hash_table_destroy(capture.graphs_by_fiber);
    dump_close(capture.recording);
    dump_close(capture.layout);
  }
}
