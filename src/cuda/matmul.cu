/*
 * matmul.cu
 * GPU (CUDA) linear layer: out = inp @ weight^T + bias, applied to every token.
 * Same math and layout as src/cpu/matmul.c. All pointers are device pointers.
 * Backward accumulates (+=).
 *
 * The forward pass and both backward products use one tiled kernel. Each
 * 16x16 block of threads computes a 16x16 tile of the output. At each step
 * along the shared dimension, the block loads a 16x16 tile of each input into
 * shared memory once, and all 256 threads reuse it. That replaces each thread
 * reading its whole row and column from global memory, cutting global reads
 * by about 16x.
 */
#include <stddef.h>
#include "ops.h"
#include "cuda_utils.h"

#define TILE 16

/*
 * matmul_tiled_kernel
 * C[m, n] (+)= sum over k of A(m, k) * Bm(k, n), for an M x N output and shared dimension K.
 * A(m, k) = A[m * a_m + k * a_k] and Bm(k, n) = B[k * b_k + n * b_n], so transposed inputs
 * only need different strides. C is row-major with N columns.
 * accumulate = 0 overwrites C, adding bias[n] if bias is not NULL; accumulate = 1 adds into C.
 * Launch with TILE x TILE threads per block and a (ceil(N/TILE), ceil(M/TILE)) grid.
 * No thread returns early: every thread must reach both __syncthreads in every step.
 */
__global__ void matmul_tiled_kernel(float *C, const float *A, const float *B, const float *bias,
                                    int M, int N, int K,
                                    size_t a_m, size_t a_k, size_t b_k, size_t b_n,
                                    int accumulate) {
    __shared__ float As[TILE][TILE + 1];  // As[m][k]; the +1 column avoids shared-memory bank conflicts
    __shared__ float Bs[TILE][TILE + 1];  // Bs[k][n]
    int tx = threadIdx.x, ty = threadIdx.y;
    int m0 = blockIdx.y * TILE, n0 = blockIdx.x * TILE;
    float sum = 0.0f;
    for (int k0 = 0; k0 < K; k0 += TILE) {
        // Load one tile of each input. Neighbouring threads (consecutive tx) read along
        // whichever dimension is contiguous in memory, so the reads are coalesced.
        int am = a_k == 1 ? m0 + ty : m0 + tx;
        int ak = a_k == 1 ? k0 + tx : k0 + ty;
        float av = am < M && ak < K ? A[am * a_m + ak * a_k] : 0.0f;
        if (a_k == 1) As[ty][tx] = av; else As[tx][ty] = av;
        int bk = b_n == 1 ? k0 + ty : k0 + tx;
        int bn = b_n == 1 ? n0 + tx : n0 + ty;
        float bv = bk < K && bn < N ? B[bk * b_k + bn * b_n] : 0.0f;
        if (b_n == 1) Bs[ty][tx] = bv; else Bs[tx][ty] = bv;
        __syncthreads();  // both tiles fully loaded
        for (int kk = 0; kk < TILE; kk++) sum += As[ty][kk] * Bs[kk][tx];
        __syncthreads();  // everyone done with these tiles before the next load overwrites them
    }
    int m = m0 + ty, n = n0 + tx;
    if (m < M && n < N) {
        size_t idx = (size_t)m * N + n;
        if (accumulate) C[idx] += sum;
        else C[idx] = sum + (bias != NULL ? bias[n] : 0.0f);
    }
}

/*
 * matmul_dbias_kernel
 * Thread o adds the column sum of dout into dbias[o]. Neighbouring threads read
 * neighbouring columns, so each row's reads are coalesced.
 */
__global__ void matmul_dbias_kernel(float *dbias, const float *dout, size_t N, int C_out) {
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= C_out) return;
    float sum = 0.0f;
    for (size_t i = 0; i < N; i++) sum += dout[i * C_out + o];
    dbias[o] += sum;
}

/* Launches matmul_tiled_kernel over an M x N output. */
static void matmul_tiled(float *C, const float *A, const float *B, const float *bias,
                         int M, int N, int K, size_t a_m, size_t a_k, size_t b_k, size_t b_n,
                         int accumulate) {
    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    matmul_tiled_kernel<<<grid, block>>>(C, A, B, bias, M, N, K, a_m, a_k, b_k, b_n, accumulate);
}

/*
 * matmul_forward
 * out:    [B*T, C_out]
 * inp:    [B*T, C_in]
 * weight: [C_out, C_in]
 * bias:   [C_out], or NULL for no bias
 */
void matmul_forward(float *out, const float *inp, const float *weight, const float *bias,
                    int B, int T, int C_in, int C_out) {
    int BT = B * T;
    // out[i, o] = sum over k of inp[i, k] * weight[o, k] + bias[o]
    matmul_tiled(out, inp, weight, bias, BT, C_out, C_in,
                 C_in, 1,   // inp(i, k) = inp[i * C_in + k]
                 1, C_in,   // weight as (k, o) = weight[o * C_in + k]
                 0);
}

/*
 * matmul_backward
 * Given dout = dLoss/dout, accumulates the three gradients:
 *   dinp[i, :]    += sum over o of dout[i, o] * weight[o, :]
 *   dweight[o, :] += sum over i of dout[i, o] * inp[i, :]
 *   dbias[o]      += sum over i of dout[i, o]
 * dinp:    [B*T, C_in]
 * dweight: [C_out, C_in]
 * dbias:   [C_out], or NULL when the layer has no bias
 * dout:    [B*T, C_out]
 * inp:     [B*T, C_in], the input saved from the forward pass
 * weight:  [C_out, C_in]
 */
void matmul_backward(float *dinp, float *dweight, float *dbias, const float *dout,
                     const float *inp, const float *weight,
                     int B, int T, int C_in, int C_out) {
    int BT = B * T;
    matmul_tiled(dinp, dout, weight, NULL, BT, C_in, C_out,
                 C_out, 1,  // dout(i, o) = dout[i * C_out + o]
                 C_in, 1,   // weight(o, k) = weight[o * C_in + k]
                 1);
    matmul_tiled(dweight, dout, inp, NULL, C_out, C_in, BT,
                 1, C_out,  // dout as (o, i) = dout[i * C_out + o]
                 C_in, 1,   // inp(i, k) = inp[i * C_in + k]
                 1);
    if (dbias != NULL) {
        matmul_dbias_kernel<<<blocks(C_out), BLOCK>>>(dbias, dout, BT, C_out);
    }
}
