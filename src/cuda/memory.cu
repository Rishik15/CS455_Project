/*
 * memory.cu
 * GPU versions of the memory ops in ops.h. x and dst are device pointers;
 * src is host memory.
 */
#include <stddef.h>
#include "ops.h"

void zero_fill(float *x, size_t n) {
    cudaMemset(x, 0, n * sizeof(float));
}

void copy_tokens(int *dst, const int *src, size_t n) {
    cudaMemcpy(dst, src, n * sizeof(int), cudaMemcpyHostToDevice);
}
