/*
 * optimizer.cu
 * AdamW on the GPU: the same API and math as src/optimizer.c, but m, v,
 * params and grads are all device memory. One thread per parameter.
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "optimizer.h"
#include "cuda_utils.h"

/* adamw_kernel: thread i updates parameter i, in the same order of operations as the CPU loop. */
__global__ void adamw_kernel(float *params, const float *grads, float *m, float *v, size_t n,
                             float lr, float beta1, float beta2, float beta1_t, float beta2_t,
                             float eps, float weight_decay) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = grads[i];
    m[i] = beta1 * m[i] + (1 - beta1) * g;
    v[i] = beta2 * v[i] + (1 - beta2) * (g * g);
    float bias_correction1 = m[i] / (1 - beta1_t);
    float bias_correction2 = v[i] / (1 - beta2_t);
    float initial_param = params[i];
    float p = initial_param - lr * (bias_correction1 / (sqrtf(bias_correction2) + eps));
    params[i] = p - lr * weight_decay * initial_param;
}

void adamw_init(AdamW *ad, size_t n, float weight_decay, float eps) {
    if (cudaMalloc((void **)&ad->m, n * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void **)&ad->v, n * sizeof(float)) != cudaSuccess) {
        fprintf(stderr, "failed to allocate memory for adamW\n");
        exit(1);
    }
    cudaMemset(ad->m, 0, n * sizeof(float));
    cudaMemset(ad->v, 0, n * sizeof(float));
    ad->n = n;
    ad->t = 0;
    ad->beta1 = 0.9f;
    ad->beta2 = 0.95f;
    ad->weight_decay = weight_decay;
    ad->eps = eps;
}

/* grads and params are device pointers. The bias-correction powers are computed on the host, like the CPU version. */
void adamw_update(AdamW *ad, float *grads, float *params, float lr) {
    ad->t++;
    float beta1_t = powf(ad->beta1, ad->t);
    float beta2_t = powf(ad->beta2, ad->t);
    adamw_kernel<<<blocks(ad->n), BLOCK>>>(params, grads, ad->m, ad->v, ad->n, lr,
                                           ad->beta1, ad->beta2, beta1_t, beta2_t,
                                           ad->eps, ad->weight_decay);
}

void adamw_free(AdamW *ad) {
    cudaFree(ad->m);
    cudaFree(ad->v);
}
