/*
 * memory.c
 * CPU versions of the memory ops in ops.h. src/cuda/memory.cu does the same
 * on GPU memory, so model.c works unchanged with either.
 */
#include <string.h>
#include "ops.h"

void zero_fill(float *x, size_t n) {
    memset(x, 0, n * sizeof(float));
}

void copy_tokens(int *dst, const int *src, size_t n) {
    memcpy(dst, src, n * sizeof(int));
}
