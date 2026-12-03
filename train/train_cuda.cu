#include <cuda_runtime.h>
#include <errno.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

extern "C" {
#include "checkpoint.h"
#include "config.h"
#include "dataloader.h"
#include "eval.h"
#include "metrics.h"
#include "model.h"
#include "optimizer.h"
#include "utils.h"
#include "../src/cuda/attention.cu"
#include "../src/cuda/crossentropy.cu"
#include "../src/cuda/encoder.cu"
#include "../src/cuda/gelu.cu"
#include "../src/cuda/layernorm.cu"
#include "../src/cuda/matmul.cu"
#include "../src/cuda/residual.cu"
#include "../src/cuda/memory.cu"
#include "../src/cuda/optimizer.cu"
}

static void check(cudaError_t err, const char *what) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
}

static void cuda_sync(const char *what) {
    check(cudaGetLastError(), what);
    check(cudaDeviceSynchronize(), what);
}

/*
 * Moves one of the model's host buffers to GPU memory: copies it, points the
 * tensor fields at the same offsets in the copy, and frees the host buffer.
 * Plain device memory, not cudaMallocManaged: on this Maxwell GPU, managed
 * memory the CPU touches is copied back and forth around every kernel launch.
 */
static float *to_device(float *host, size_t n, float **fields, int count) {
    float *dev;
    check(cudaMalloc((void **)&dev, n * sizeof(float)), "cudaMalloc");
    check(cudaMemcpy(dev, host, n * sizeof(float), cudaMemcpyHostToDevice), "copy to GPU");
    for (int i = 0; i < count; i++) fields[i] = dev + (fields[i] - host);
    free(host);
    return dev;
}

/* Same for the token buffers, which gpt_forward fills with copy_tokens. */
static int *tokens_to_device(int *host, size_t n) {
    int *dev;
    check(cudaMalloc((void **)&dev, n * sizeof(int)), "cudaMalloc");
    free(host);
    return dev;
}

static void model_to_cuda(GPT *m) {
    size_t tokens = (size_t)m->max_batch * m->max_seq;
    m->params_memory = to_device(m->params_memory, m->num_parameters,
                                 (float **)&m->params, NUM_PARAM_TENSORS);
    m->grads_memory = to_device(m->grads_memory, m->num_parameters,
                                (float **)&m->grads, NUM_PARAM_TENSORS);
    m->acts_memory = to_device(m->acts_memory, m->num_activations,
                               (float **)&m->acts, NUM_ACT_TENSORS);
    m->grads_acts_memory = to_device(m->grads_acts_memory, m->num_activations,
                                     (float **)&m->grads_acts, NUM_ACT_TENSORS);
    m->inputs = tokens_to_device(m->inputs, tokens);
    m->targets = tokens_to_device(m->targets, tokens);
}

static void model_free_cuda(GPT *m) {
    cudaFree(m->params_memory);
    cudaFree(m->grads_memory);
    cudaFree(m->acts_memory);
    cudaFree(m->grads_acts_memory);
    cudaFree(m->inputs);
    cudaFree(m->targets);
    memset(m, 0, sizeof(*m));
}

/* Copies the weights to the host, checks they are finite, and saves them. Returns 0 on success. */
static int save_checkpoint(const char *path, const GPT *m) {
    float *host = (float *)malloc(m->num_parameters * sizeof(float));
    if (host == NULL) return -1;
    check(cudaMemcpy(host, m->params_memory, m->num_parameters * sizeof(float),
                     cudaMemcpyDeviceToHost), "copy weights to host");
    int failed = 0;
    for (size_t i = 0; i < m->num_parameters; i++) {
        if (!isfinite(host[i])) {
            fprintf(stderr, "Non-finite parameter after update; checkpoint not saved.\n");
            failed = 1;
            break;
        }
    }
    if (!failed) {
        GPT view = *m;  // the same model, pointing at the host copy of the weights
        view.params_memory = host;
        failed = checkpoint_save(path, &view) != 0;
    }
    free(host);
    return failed ? -1 : 0;
}

static int make_directory(const char *path) {
    if (mkdir(path, 0755) == 0) return 0;
    struct stat st;
    return errno == EEXIST && stat(path, &st) == 0 && S_ISDIR(st.st_mode) ? 0 : -1;
}

static int copy_file(const char *source, const char *destination) {
    FILE *in = fopen(source, "rb");
    if (!in) return -1;
    FILE *out = fopen(destination, "wb");
    if (!out) { fclose(in); return -1; }
    unsigned char buffer[8192];
    size_t n;
    int failed = 0;
    while ((n = fread(buffer, 1, sizeof(buffer), in)) != 0) {
        if (fwrite(buffer, 1, n, out) != n) { failed = 1; break; }
    }
    if (ferror(in)) failed = 1;
    if (fclose(in)) failed = 1;
    if (fclose(out)) failed = 1;
    return failed ? -1 : 0;
}

int main(void) {
    const int B = 32, T = 256;
    const int max_steps = 500;
    const float learning_rate = 0.001f;
    const uint64_t seed = 0xbad;
    const float weight_decay = 0.01f, epsilon = 1e-8f;
    int status = EXIT_FAILURE;
    FILE *csv = NULL;
    setvbuf(stdout, NULL, _IOLBF, 0);

    cudaDeviceProp prop;
    check(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
    printf("Device: %s\n", prop.name);

    time_t started_at = time(NULL);
    struct tm local_start;
    char run_dir[128], checkpoint_path[160], vocab_path[160], merges_path[160];
    if (started_at == (time_t)-1 || !localtime_r(&started_at, &local_start) ||
        !strftime(run_dir, sizeof(run_dir),
                  "checkpoints/cuda-%Y%m%d-%H%M%S-XXXXXX", &local_start)) {
        fprintf(stderr, "Could not determine the run start time.\n");
        return EXIT_FAILURE;
    }
    if (make_directory("checkpoints") || !mkdtemp(run_dir)) {
        fprintf(stderr, "Could not create run directory: %s\n", strerror(errno));
        return EXIT_FAILURE;
    }
    snprintf(checkpoint_path, sizeof(checkpoint_path), "%s/model.bin", run_dir);
    snprintf(vocab_path, sizeof(vocab_path), "%s/vocab.bin", run_dir);
    snprintf(merges_path, sizeof(merges_path), "%s/merges.bin", run_dir);
    if (copy_file("data/vocab.bin", vocab_path) ||
        copy_file("data/merges.bin", merges_path)) {
        fprintf(stderr, "Could not prepare %s and its tokenizer files.\n", run_dir);
        return EXIT_FAILURE;
    }
    printf("Run directory: %s\n", run_dir);

    GPT model = {0};
    gpt_build(&model, gpt_config_default(), B, T, seed);
    gpt_print_summary(&model);
    model_to_cuda(&model);
    AdamW optimizer = {0};
    adamw_init(&optimizer, model.num_parameters, weight_decay, epsilon);
    DataLoader loader = {0};
    dataloader_init(&loader, "data/train.bin", B, T);
    DataLoader val_loader = {0};
    dataloader_init(&val_loader, "data/val.bin", B, T);
    // declared before the first goto: nvcc is C++, which does not allow jumping over initialized variables
    int steps = 0, val_runs = 0;
    float loss = 0, val_loss = 0, final_test_loss = 0;
    double train_time = 0, val_time = 0, test_time = 0, test_start = 0;
    csv = metrics_open("cuda", run_dir, 1);
    if (csv == NULL) {
        fprintf(stderr, "Could not create the metrics file.\n");
        goto cleanup;
    }
    printf("Training: B=%d T=%d lr=%g tokens=%zu budget=%d steps, validation every %d steps\n",
           B, T, learning_rate, loader.num_tokens, max_steps, VAL_EVERY);

    do {
        double step_start = time_seconds();
        dataloader_next(&loader);
        loss = gpt_forward(&model, loader.inputs, loader.targets, B, T);
        cuda_sync("forward");
        if (!isfinite(loss)) {
            fprintf(stderr, "Non-finite loss at step %d; checkpoint not saved.\n", steps + 1);
            goto cleanup;
        }
        gpt_zero_grad(&model);
        gpt_backward(&model);
        cuda_sync("backward");
        adamw_update(&optimizer, model.grads_memory, model.params_memory, learning_rate);
        cuda_sync("update");  // wait for the GPU before reading the clock
        steps++;
        train_time += time_seconds() - step_start;

        // validate every VAL_EVERY steps and after the last step
        val_loss = NAN;
        if (steps % VAL_EVERY == 0 || steps == max_steps) {
            double val_start = time_seconds();
            val_loss = eval_loss(&model, &val_loader, VAL_BATCHES, B, 0);
            cuda_sync("validation");
            val_time += time_seconds() - val_start;
            val_runs++;
        }
        metrics_write(csv, steps, (double)steps * B * T, loader.num_tokens,
                      loss, val_loss, NAN, train_time, val_time);
        printf("Step %d | Loss: %.6f | Train time: %.3fs", steps, loss, train_time);
        if (!isnan(val_loss)) printf(" | Val loss: %.6f", val_loss);
        printf("\n");
    } while (steps < max_steps);

    // final test metric on batches validation never used
    test_start = time_seconds();
    final_test_loss = test_loss(&model, &val_loader, B, 0);
    cuda_sync("test");
    test_time = time_seconds() - test_start;
    if (save_checkpoint(checkpoint_path, &model)) goto cleanup;
    metrics_write(csv, steps, (double)steps * B * T, loader.num_tokens,
                  loss, val_loss, final_test_loss, train_time, val_time);
    printf("Saved weights: %s\n", checkpoint_path);
    printf("Completed %d steps in %.3fs training time (%.1f tokens/s). Final batch loss: %.6f\n",
           steps, train_time, (double)steps * B * T / train_time, loss);
    printf("Validation: final loss %.6f, %d runs of %d tokens in %.3fs\n",
           val_loss, val_runs, VAL_BATCHES * B * T, val_time);
    printf("Test: loss %.6f over %d tokens in %.3fs\n",
           final_test_loss, TEST_BATCHES * B * T, test_time);
    status = EXIT_SUCCESS;
cleanup:
    if (csv) fclose(csv);
    dataloader_free(&loader);
    dataloader_free(&val_loader);
    adamw_free(&optimizer);
    model_free_cuda(&model);
    return status;
}
