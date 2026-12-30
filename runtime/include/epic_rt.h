// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_RUNTIME_EPIC_RT_H
#define EPIC_RUNTIME_EPIC_RT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "epic_kernel_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

// The descriptor MLIR passes for a memref<?xi8>: allocated, aligned, offset,
// sizes[1], strides[1].
typedef struct {
  int8_t *allocated;
  int8_t *aligned;
  int64_t offset;
  int64_t size;
  int64_t stride;
} EpicByteBuffer;

static inline EpicByteBuffer epic_byte_buffer(void *base, int64_t bytes) {
  EpicByteBuffer buffer = {(int8_t *)base, (int8_t *)base, 0, bytes, 1};
  return buffer;
}

typedef void (*EpicNodeFunc)(intptr_t instance);

// The status a call ends with. A call that does not end in EPIC_CALL_DONE
// returned its storage and created no result.
enum {
  EPIC_CALL_DONE = 0,
  EPIC_CALL_ASSERT_FAILED = 1,
  EPIC_CALL_NO_STORAGE = 2,
  EPIC_CALL_BAD_BINDING = 3,
  EPIC_CALL_INPUT_FAILED = 4,
};

#define EPIC_MEMORY_SLM (-1)
// Temporary SLM whose contents only cross replayed transfers.
#define EPIC_MEMORY_STAGING (-2)
// Page-aligned SLM reserved exclusively for immutable FTL input.
#define EPIC_MEMORY_FLASH_PAGES (-3)

#define EPIC_MEMORY_FLASH (-4)

typedef struct {
  int16_t space;
  bool result;
  bool temporary;
} EpicParamDesc;

typedef struct {
  const EpicKernelFunc *entries;
  const EpicKernelLayout *layouts;
  int64_t count;
} EpicKernelTable;

#define EPIC_PROGRAM_ABI_VERSION 5

typedef struct {
  const char *program;
  const char *model;
  epic_bytes_t page_bytes;
  EpicNodeFunc exec;
  int32_t abi_version;
  int32_t num_params;
  const EpicParamDesc *params;
  int32_t data_bytes;
  int32_t num_nodes;
  int32_t frame_bytes;
  int32_t kernel_workers;
  int32_t kernel_queue_depth;
  epic_unit_id_t kernel_unit_id;
  EpicKernelTable kernels[EPIC_NUM_UNITS];
} EpicProgramDesc;

#define EPIC_RT_INDEX(name) intptr_t name
#define EPIC_RT_I32(name) int32_t name
#define EPIC_RT_ADDRESS(name) void *name
#define EPIC_RT_NODE(name) EpicNodeFunc name
#define EPIC_RT_PPA_IN(name) const epic_ppa_t *name
#define EPIC_RT_PPA_OUT(name) epic_ppa_t *name
#define EPIC_RT_LPN_IN(name) const epic_lpn_t *name
#define EPIC_RT_ORDINAL_OUT(name) epic_ordinal_t *name
#define EPIC_RT_POSITIONS_IN(name) const int32_t *name
#define EPIC_RT_PROTOTYPE_VOID(symbol, ...) void symbol(__VA_ARGS__)
#define EPIC_RT_PROTOTYPE_INDEX(symbol, ...) intptr_t symbol(__VA_ARGS__)
// MLIR's C interface (`llvm.emit_c_interface`) returns a memref through a
// descriptor pointer passed first, under the `_mlir_ciface_` prefix.
#define EPIC_RT_PROTOTYPE_BUFFER(symbol, ...)                                  \
  void _mlir_ciface_##symbol(EpicByteBuffer *out, __VA_ARGS__)
#define EPIC_RT_WORKER_ENTRY(RESULT, symbol, ...)
#define EPIC_RT_ENTRY(RESULT, symbol, ...)                                     \
  EPIC_RT_PROTOTYPE_##RESULT(symbol, __VA_ARGS__);
#include "epic_rt_abi.def"
#undef EPIC_RT_INDEX
#undef EPIC_RT_I32
#undef EPIC_RT_ADDRESS
#undef EPIC_RT_NODE
#undef EPIC_RT_PPA_IN
#undef EPIC_RT_PPA_OUT
#undef EPIC_RT_LPN_IN
#undef EPIC_RT_ORDINAL_OUT
#undef EPIC_RT_POSITIONS_IN
#undef EPIC_RT_PROTOTYPE_VOID
#undef EPIC_RT_PROTOTYPE_INDEX
#undef EPIC_RT_PROTOTYPE_BUFFER

#ifdef __cplusplus
}
#endif

#endif
