// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_RUNTIME_EPIC_TYPES_H
#define EPIC_RUNTIME_EPIC_TYPES_H

#include <stdint.h>

/// A logical page, counted from epic_ppn_translate's first_page.
typedef int32_t epic_lpn_t;

typedef int64_t epic_ppa_t;

typedef int32_t epic_ordinal_t;

typedef int64_t epic_ns_t;

typedef int64_t epic_bytes_t;

enum {
#define EPIC_RT_UNIT(CONSTANT, kind, number) EPIC_UNIT_##CONSTANT = number,
#include "epic_rt_abi.def"
  EPIC_NUM_UNITS,
};

typedef int32_t epic_unit_id_t;

enum { EPIC_DMA_SLM_TO_LOCAL = 1, EPIC_DMA_LOCAL_TO_SLM = 2 };

#endif
