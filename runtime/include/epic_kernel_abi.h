// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_RUNTIME_EPIC_KERNEL_ABI_H
#define EPIC_RUNTIME_EPIC_KERNEL_ABI_H

#include <stdint.h>

#include "epic_types.h"

typedef void (*EpicKernelFunc)(intptr_t instance, intptr_t worker, void *args);

#define EPIC_C_INTERFACE_PREFIX "_mlir_ciface_"

/// One word of a kernel's argument record. A scalar holds its bits zero-extended
/// and is read from the word's low bytes, the first on a little-endian unit;
/// a memref takes EPIC_MEMREF_WORDS(rank) words in MLIR's descriptor order.
typedef int64_t epic_record_word_t;

#define EPIC_MEMREF_ALLOCATED_WORD 0
#define EPIC_MEMREF_ALIGNED_WORD 1
#define EPIC_MEMREF_OFFSET_WORD 2
#define EPIC_MEMREF_SIZES_WORD 3
#define EPIC_MEMREF_STRIDES_WORD(rank) (3 + (rank))
#define EPIC_MEMREF_WORDS(rank) (3 + 2 * (rank))

#define EPIC_OPERAND_MEMREF 0
#define EPIC_OPERAND_INDEX 1
#define EPIC_OPERAND_INTEGER 2
#define EPIC_OPERAND_FLOAT 3

typedef struct {
  int32_t word;
  int32_t kind;
  int32_t flash;
} EpicRecordOperand;

typedef struct {
  const char *symbol;
  epic_bytes_t record_bytes;
  int32_t num_operands;
  const EpicRecordOperand *operands;
} EpicKernelLayout;

#ifdef __cplusplus
extern "C" {
#endif

#define EPIC_RT_INDEX(name) intptr_t name
#define EPIC_RT_I32(name) int32_t name
#define EPIC_RT_PPA_IN(name) const epic_ppa_t *name
#define EPIC_RT_PROTOTYPE_VOID(symbol, ...) void symbol(__VA_ARGS__)
#define EPIC_RT_PROTOTYPE_INDEX(symbol, ...) intptr_t symbol(__VA_ARGS__)
#define EPIC_RT_WORKER_ENTRY(RESULT, symbol, ...)                              \
  EPIC_RT_PROTOTYPE_##RESULT(symbol, __VA_ARGS__);
#include "epic_rt_abi.def"
#undef EPIC_RT_INDEX
#undef EPIC_RT_I32
#undef EPIC_RT_PPA_IN
#undef EPIC_RT_PROTOTYPE_VOID
#undef EPIC_RT_PROTOTYPE_INDEX

#ifdef __cplusplus
}
#endif

#endif
