// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifdef __riscv_vector
#include <riscv_vector.h>
#endif
#include <stddef.h>
#include <stdint.h>

static void copy_forward(uint8_t *to, const uint8_t *from, size_t bytes) {
#ifdef __riscv_vector
  for (size_t n; bytes; bytes -= n, to += n, from += n) {
    n = __riscv_vsetvl_e8m8(bytes);
    __riscv_vse8(to, __riscv_vle8_v_u8m8(from, n), n);
  }
#else
  for (size_t i = 0; i < bytes; ++i)
    to[i] = from[i];
#endif
}

void *memcpy(void *destination, const void *source, size_t bytes) {
  copy_forward(destination, source, bytes);
  return destination;
}

void *memset(void *destination, int value, size_t bytes) {
  uint8_t *to = destination;
#ifdef __riscv_vector
  size_t n = __riscv_vsetvl_e8m8(bytes);
  vuint8m8_t fill = __riscv_vmv_v_x_u8m8((uint8_t)value, n);
  for (; bytes; bytes -= n, to += n) {
    n = __riscv_vsetvl_e8m8(bytes);
    __riscv_vse8(to, fill, n);
  }
#else
  for (size_t i = 0; i < bytes; ++i)
    to[i] = value;
#endif
  return destination;
}

void *memmove(void *destination, const void *source, size_t bytes) {
  uint8_t *to = destination;
  const uint8_t *from = source;
  if ((uintptr_t)to - (uintptr_t)from >= bytes) {
    copy_forward(to, from, bytes);
    return destination;
  }
  while (bytes) {
#ifdef __riscv_vector
    size_t n = __riscv_vsetvl_e8m8(bytes);
    bytes -= n;
    __riscv_vse8(to + bytes, __riscv_vle8_v_u8m8(from + bytes, n), n);
#else
    --bytes;
    to[bytes] = from[bytes];
#endif
  }
  return destination;
}

int memcmp(const void *left, const void *right, size_t bytes) {
  const uint8_t *a = left, *b = right;
  for (size_t i = 0; i < bytes; ++i)
    if (a[i] != b[i])
      return a[i] - b[i];
  return 0;
}
