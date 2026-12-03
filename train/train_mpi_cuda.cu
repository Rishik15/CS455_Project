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
#include <mpi.h>

#define MASTER 0

/*
 * TODO:
 * Check on the GPU SELECTION
 */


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

static float *to_managed(float *host, size_t n, float **fields, int count) {
    float *dev;
    check(cudaMallocManaged(&dev, n * sizeof(float)), "cudaMallocManaged");
    memcpy(dev, host, n * sizeof(float));
    for (int i = 0; i < count; i++) fields[i] = dev + (fields[i] - host);
    free(host);
    return dev;
}

static int *to_pinned(int *host, size_t n) {
    int *dev;
    check(cudaMallocHost(&dev, n * sizeof(int)), "cudaMallocHost");
    free(host);
    return dev;
}

static void model_to_cuda(GPT *m) {
    size_t tokens = (size_t)m->max_batch * m->max_seq;
    m->params_memory = to_managed(m->params_memory, m->num_parameters,
                                  (float **)&m->params, NUM_PARAM_TENSORS);
    m->grads_memory = to_managed(m->grads_memory, m->num_parameters,
                                 (float **)&m->grads, NUM_PARAM_TENSORS);
    m->acts_memory = to_managed(m->acts_memory, m->num_activations,
                                (float **)&m->acts, NUM_ACT_TENSORS);
    m->grads_acts_memory = to_managed(m->grads_acts_memory, m->num_activations,
                                      (float **)&m->grads_acts, NUM_ACT_TENSORS);
    m->inputs = to_pinned(m->inputs, tokens);
    m->targets = to_pinned(m->targets, tokens);
}

static void model_free_cuda(GPT *m) {
    cudaFree(m->params_memory);
    cudaFree(m->grads_memory);
    cudaFree(m->acts_memory);
    cudaFree(m->grads_acts_memory);
    cudaFreeHost(m->inputs);
    cudaFreeHost(m->targets);
    memset(m, 0, sizeof(*m));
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

int main(int argc, char** argv) {
    const int B = 32, T = 256;
    const int max_steps = 500;
    const float learning_rate = 0.001f;
    const uint64_t seed = 0xbad;
    const float weight_decay = 0.01f, epsilon = 1e-8f;
    int status = EXIT_FAILURE;
    FILE *csv = NULL;
    setvbuf(stdout, NULL, _IOLBF, 0);

    /*
    * Set Up the MPI communication world for the training
    */
    int my_rank, num_procs;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &num_procs);
    int exit_early = 0;

    if (B%num_procs != 0) {
        if (my_rank == MASTER) {
            fprintf(stderr, "Could not evenly split batches\n");
        }
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    int local_B = B/num_procs; //split the batches evenly through the available process

    cudaDeviceProp prop;
    check(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
    printf("Device: %s\n", prop.name);

    time_t started_at = time(NULL);
    struct tm local_start;
    char run_dir[128], checkpoint_path[160], vocab_path[160], merges_path[160];
    if (my_rank == MASTER) {
        if (started_at == (time_t)-1 || !localtime_r(&started_at, &local_start) ||
            !strftime(run_dir, sizeof(run_dir),
                      "checkpoints/mpi-cuda-%Y%m%d-%H%M%S-XXXXXX", &local_start)) {
            fprintf(stderr, "Could not determine the run start time.\n");
            exit_early = 1;
            goto early_exit;
                      }
        if (make_directory("checkpoints") || !mkdtemp(run_dir)) {
            fprintf(stderr, "Could not create run directory: %s\n", strerror(errno));
            exit_early = 1;
            goto early_exit;
        }
        snprintf(checkpoint_path, sizeof(checkpoint_path), "%s/model.bin", run_dir);
        snprintf(vocab_path, sizeof(vocab_path), "%s/vocab.bin", run_dir);
        snprintf(merges_path, sizeof(merges_path), "%s/merges.bin", run_dir);
        if (copy_file("data/vocab.bin", vocab_path) ||
            copy_file("data/merges.bin", merges_path)) {
            fprintf(stderr, "Could not prepare %s and its tokenizer files.\n", run_dir);
            exit_early = 1;
            goto early_exit;
            }
        printf("Run directory: %s\n", run_dir);
        csv = metrics_open("mpi-cuda", run_dir);
        if (csv == NULL) {
            fprintf(stderr, "Could not create the metrics file.\n");
            exit_early = 1;
        }
    }
    early_exit:
        MPI_Bcast(&exit_early, 1, MPI_INT, MASTER, MPI_COMM_WORLD);
        if (exit_early) {
            MPI_Finalize();
            return EXIT_FAILURE;
        }

    GPT model = {0};
    gpt_build(&model, gpt_config_default(), local_B, T, seed);
    if (my_rank == MASTER) {gpt_print_summary(&model);}
    model_to_cuda(&model);
    AdamW optimizer = {0};
    adamw_init(&optimizer, model.num_parameters, weight_decay, epsilon);
    DataLoader loader = {0};
    dataloader_init(&loader, "data/train.bin", local_B, T);
    DataLoader val_loader = {0};
    dataloader_init(&val_loader, "data/val.bin", local_B, T);
    if (my_rank==MASTER) {
        printf("Training: B=%d T=%d lr=%g tokens=%zu budget=%d steps, validation every step\n",
               B, T, learning_rate, loader.num_tokens, max_steps);
    }

    // declared before the first goto: nvcc is C++, which does not allow jumping over initialized variables
    int steps = 0;
    float loss = 0, val_loss = 0, local_val_loss = 0, local_test_loss = 0, final_test_loss = 0;
    double train_time = 0, val_time = 0, test_time = 0, test_start = 0;
    int flag;
    int local_flag;

    do {
        local_flag = 0;
        flag = 0;
        MPI_Barrier(MPI_COMM_WORLD);
        double step_start = time_seconds();
        dataloader_next_MPI(&loader, B, my_rank);
        loss = gpt_forward(&model, loader.inputs, loader.targets, local_B, T);
        cuda_sync("forward");
        if (!isfinite(loss)) {
            local_flag = 1;
        }
        MPI_Allreduce(&local_flag, &flag, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
        if (flag) {
            if (my_rank == MASTER) {
                fprintf(stderr, "Non-finite loss at step %d; checkpoint not saved.\n", steps + 1);
            }
            goto cleanup;
        }

        // every rank has the same number of tokens, so the average of the losses is the batch loss serial reports
        MPI_Allreduce(MPI_IN_PLACE, &loss, 1, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
        loss /= num_procs;

        gpt_zero_grad(&model);
        gpt_backward(&model);
        cuda_sync("backward");
        MPI_Allreduce(MPI_IN_PLACE, model.grads_memory, model.num_parameters, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
        for (size_t i=0; i<model.num_parameters; i++) {model.grads_memory[i] /= num_procs;}
        adamw_update(&optimizer, model.grads_memory, model.params_memory, learning_rate);
        steps++;
        train_time += time_seconds() - step_start;

        // each rank evaluates its share of the same batches serial uses
        MPI_Barrier(MPI_COMM_WORLD);
        double val_start = time_seconds();
        local_val_loss = eval_loss(&model, &val_loader, VAL_BATCHES, B, my_rank);
        cuda_sync("validation");
        MPI_Allreduce(&local_val_loss, &val_loss, 1, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
        val_loss /= num_procs;
        val_time += time_seconds() - val_start;

        if (my_rank == MASTER) {
            metrics_write(csv, steps, (double)steps * B * T, loader.num_tokens,
                          loss, val_loss, NAN, train_time, val_time);
            printf("Step %d | Loss: %.6f | Val loss: %.6f | Train time: %.3fs\n",
                   steps, loss, val_loss, train_time);
        }
    } while (steps < max_steps);

    // final test metric on batches the per-step validation never used
    MPI_Barrier(MPI_COMM_WORLD);
    test_start = time_seconds();
    local_test_loss = test_loss(&model, &val_loader, B, my_rank);
    cuda_sync("test");
    MPI_Allreduce(&local_test_loss, &final_test_loss, 1, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
    final_test_loss /= num_procs;
    test_time = time_seconds() - test_start;

    if (my_rank == MASTER) {
        if (checkpoint_save(checkpoint_path, &model)) goto cleanup;
        metrics_write(csv, steps, (double)steps * B * T, loader.num_tokens,
                      loss, val_loss, final_test_loss, train_time, val_time);
        printf("Saved weights: %s\n", checkpoint_path);
        printf("Completed %d steps in %.3fs training time (%.1f tokens/s). Final batch loss: %.6f\n",
               steps, train_time, (double)steps * B * T / train_time, loss);
        printf("Validation: final loss %.6f, %d runs of %d tokens in %.3fs\n",
               val_loss, steps, VAL_BATCHES * B * T, val_time);
        printf("Test: loss %.6f over %d tokens in %.3fs\n",
               final_test_loss, TEST_BATCHES * B * T, test_time);
    }
    status = EXIT_SUCCESS;
cleanup:
    if (csv) fclose(csv);
    dataloader_free(&loader);
    dataloader_free(&val_loader);
    adamw_free(&optimizer);
    model_free_cuda(&model);
    MPI_Finalize();
    return status;
}
