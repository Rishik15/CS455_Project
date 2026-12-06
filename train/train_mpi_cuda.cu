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

/*
 * Training settings. The defaults are the benchmark run; command-line options
 * change them for the long run (see usage below).
 */
typedef struct {
    int batch;               // sequences per step, over all ranks
    int seq_len;             // tokens per sequence
    int steps;
    int layers, channels, heads;
    float lr;                // peak learning rate
    float min_lr;            // learning rate at the end of the cosine decay
    int warmup;              // steps of linear warmup
    int val_every;
    int ckpt_every;          // also save a checkpoint every this many steps; 0 = only at the end
    const char *train_path;
    const char *name;        // metrics folder and checkpoint folder prefix
} Settings;

static void usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s [options]   (no options = the benchmark run)\n"
            "  --steps N        training steps (500)\n"
            "  --batch N        sequences per step over all ranks (32)\n"
            "  --seq N          tokens per sequence (256)\n"
            "  --layers N --channels N --heads N   model shape (6, 128, 4)\n"
            "  --lr X           peak learning rate (0.001)\n"
            "  --min-lr X       final learning rate of the cosine decay (same as --lr: constant)\n"
            "  --warmup N       linear warmup steps (0)\n"
            "  --val-every N    validate every N steps (%d)\n"
            "  --ckpt-every N   also save a checkpoint every N steps (0: only at the end)\n"
            "  --train PATH     training tokens (data/train.bin)\n"
            "  --name NAME      metrics and checkpoint name (mpi-cuda)\n", prog, VAL_EVERY);
}

/* Reads the options into s. Returns 0, or -1 for a bad or unknown option. */
static int parse_args(int argc, char **argv, Settings *s) {
    Settings defaults = {32, 256, 500, 6, 128, 4, 0.001f, -1.0f, 0, VAL_EVERY, 0, "data/train.bin", "mpi-cuda"};
    *s = defaults;
    for (int i = 1; i < argc; i++) {
        const char *opt = argv[i];
        if (i + 1 >= argc) return -1;
        const char *val = argv[++i];
        char *end = NULL;
        long n = strtol(val, &end, 10);
        int is_int = *val && *end == 0 && n > 0 && n < 1000000000;
        float x = strtof(val, &end);
        int is_float = *val && *end == 0 && x > 0;
        if (!strcmp(opt, "--steps") && is_int) s->steps = (int)n;
        else if (!strcmp(opt, "--batch") && is_int) s->batch = (int)n;
        else if (!strcmp(opt, "--seq") && is_int) s->seq_len = (int)n;
        else if (!strcmp(opt, "--layers") && is_int) s->layers = (int)n;
        else if (!strcmp(opt, "--channels") && is_int) s->channels = (int)n;
        else if (!strcmp(opt, "--heads") && is_int) s->heads = (int)n;
        else if (!strcmp(opt, "--lr") && is_float) s->lr = x;
        else if (!strcmp(opt, "--min-lr") && is_float) s->min_lr = x;
        else if (!strcmp(opt, "--warmup") && (is_int || !strcmp(val, "0"))) s->warmup = (int)n;
        else if (!strcmp(opt, "--val-every") && is_int) s->val_every = (int)n;
        else if (!strcmp(opt, "--ckpt-every") && (is_int || !strcmp(val, "0"))) s->ckpt_every = (int)n;
        else if (!strcmp(opt, "--train")) s->train_path = val;
        else if (!strcmp(opt, "--name") && strlen(val) < 40) s->name = val;
        else return -1;
    }
    if (s->min_lr < 0) s->min_lr = s->lr;
    return s->channels % s->heads == 0 && s->warmup < s->steps ? 0 : -1;
}

/*
 * Learning rate for a step (counted from 1): linear warmup to s->lr over
 * s->warmup steps, then cosine decay to s->min_lr at the last step. With the
 * defaults (no warmup, min_lr == lr) this is exactly s->lr every step.
 */
static float learning_rate_at(const Settings *s, int step) {
    if (step <= s->warmup) return s->lr * step / s->warmup;
    float progress = (float)(step - s->warmup) / (s->steps - s->warmup);
    return s->min_lr + 0.5f * (s->lr - s->min_lr) * (1.0f + cosf(3.14159265f * progress));
}

int main(int argc, char** argv) {
    Settings set;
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

    if (parse_args(argc, argv, &set) != 0) {
        if (my_rank == MASTER) usage(argv[0]);
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    const int B = set.batch, T = set.seq_len, max_steps = set.steps;
    GPTConfig config = gpt_config_default();
    // keep the default context (256) unless --seq asks for more: a smaller position table would
    // draw different random starting weights, so short test runs would no longer match serial
    if (T > config.max_seq_len) config.max_seq_len = T;
    config.n_layers = set.layers;
    config.channels = set.channels;
    config.n_heads = set.heads;

    if (B%num_procs != 0) {
        if (my_rank == MASTER) {
            fprintf(stderr, "Could not evenly split batches\n");
        }
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    int local_B = B/num_procs; //split the batches evenly through the available process

    // one GPU per rank: the ranks on each machine take GPUs 0, 1, ... in order.
    // Launch with mpirun --map-by node so each laptop gets one rank for its one GPU.
    MPI_Comm node_comm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node_comm);
    int local_rank, local_size, gpu_count = 0;
    MPI_Comm_rank(node_comm, &local_rank);
    MPI_Comm_size(node_comm, &local_size);
    MPI_Comm_free(&node_comm);
    if (cudaGetDeviceCount(&gpu_count) != cudaSuccess) gpu_count = 0;
    int too_many_ranks = local_size > gpu_count;
    MPI_Allreduce(MPI_IN_PLACE, &too_many_ranks, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
    if (too_many_ranks) {
        if (my_rank == MASTER) {
            fprintf(stderr, "More ranks on one machine than GPUs; launch with mpirun --map-by node.\n");
        }
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    check(cudaSetDevice(local_rank), "cudaSetDevice");
    cudaDeviceProp prop;
    check(cudaGetDeviceProperties(&prop, local_rank), "cudaGetDeviceProperties");
    printf("Rank %d: GPU %d, %s\n", my_rank, local_rank, prop.name);

    time_t started_at = time(NULL);
    struct tm local_start;
    char run_dir[128], checkpoint_path[160], vocab_path[160], merges_path[160], run_format[96];
    snprintf(run_format, sizeof(run_format), "checkpoints/%s-%%Y%%m%%d-%%H%%M%%S-XXXXXX", set.name);
    if (my_rank == MASTER) {
        if (started_at == (time_t)-1 || !localtime_r(&started_at, &local_start) ||
            !strftime(run_dir, sizeof(run_dir), run_format, &local_start)) {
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
        csv = metrics_open(set.name, run_dir, num_procs);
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
    gpt_build(&model, config, local_B, T, seed);
    if (my_rank == MASTER) {gpt_print_summary(&model);}
    // every rank builds the same weights from the seed, but box2's math library differs from the
    // other nodes', so use rank 0's weights everywhere to be sure all ranks start identical
    MPI_Bcast(model.params_memory, (int)model.num_parameters, MPI_FLOAT, MASTER, MPI_COMM_WORLD);
    model_to_cuda(&model);
    AdamW optimizer = {0};
    adamw_init(&optimizer, model.num_parameters, weight_decay, epsilon);
    DataLoader loader = {0};
    dataloader_init(&loader, set.train_path, local_B, T);
    DataLoader val_loader = {0};
    dataloader_init(&val_loader, "data/val.bin", local_B, T);
    if (my_rank==MASTER) {
        printf("Training: B=%d T=%d lr=%g tokens=%zu budget=%d steps, validation every %d steps\n",
               B, T, set.lr, loader.num_tokens, max_steps, set.val_every);
        if (set.warmup > 0 || set.min_lr != set.lr) {
            printf("Learning rate: warmup %d steps to %g, cosine decay to %g\n",
                   set.warmup, set.lr, set.min_lr);
        }
        printf("Training data: %s (%.1f passes over it in this run)\n", set.train_path,
               (double)max_steps * B * T / loader.num_tokens);
    }

    // declared before the first goto: nvcc is C++, which does not allow jumping over initialized variables
    int steps = 0, val_runs = 0;
    float loss = 0, val_loss = 0, local_val_loss = 0, local_test_loss = 0, final_test_loss = 0;
    // Open MPI here is not CUDA-aware, so gradients are averaged in host memory.
    // Pinned (page-locked) memory makes the GPU <-> host copies faster.
    float *grads_host = NULL;
    check(cudaMallocHost((void **)&grads_host, model.num_parameters * sizeof(float)), "cudaMallocHost");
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
        check(cudaMemcpy(grads_host, model.grads_memory, model.num_parameters * sizeof(float),
                         cudaMemcpyDeviceToHost), "copy gradients to host");
        MPI_Allreduce(MPI_IN_PLACE, grads_host, model.num_parameters, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
        for (size_t i=0; i<model.num_parameters; i++) {grads_host[i] /= num_procs;}
        check(cudaMemcpy(model.grads_memory, grads_host, model.num_parameters * sizeof(float),
                         cudaMemcpyHostToDevice), "copy gradients to GPU");
        adamw_update(&optimizer, model.grads_memory, model.params_memory, learning_rate_at(&set, steps + 1));
        cuda_sync("update");  // wait for the GPU before reading the clock
        steps++;
        train_time += time_seconds() - step_start;

        // periodic checkpoint for long runs, rank 0 only and outside the timed part. A failed
        // save only warns: jumping to cleanup on rank 0 alone would leave the others waiting.
        if (my_rank == MASTER && set.ckpt_every > 0 && steps % set.ckpt_every == 0) {
            if (save_checkpoint(checkpoint_path, &model) == 0) printf("Saved weights: %s\n", checkpoint_path);
            else fprintf(stderr, "Could not save the checkpoint at step %d; continuing.\n", steps);
        }

        // validate every set.val_every steps and after the last step. steps is the same on every
        // rank, so all ranks take this branch together. Each rank evaluates its share of the
        // same batches serial uses.
        val_loss = NAN;
        if (steps % set.val_every == 0 || steps == max_steps) {
            MPI_Barrier(MPI_COMM_WORLD);
            double val_start = time_seconds();
            local_val_loss = eval_loss(&model, &val_loader, VAL_BATCHES, B, my_rank);
            cuda_sync("validation");
            MPI_Allreduce(&local_val_loss, &val_loss, 1, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
            val_loss /= num_procs;
            val_time += time_seconds() - val_start;
            val_runs++;
        }

        if (my_rank == MASTER) {
            metrics_write(csv, steps, (double)steps * B * T, loader.num_tokens,
                          loss, val_loss, NAN, train_time, val_time);
            double eta = (train_time + val_time) / steps * (max_steps - steps) / 60.0;
            printf("Step %d | Loss: %.6f | Train time: %.3fs", steps, loss, train_time);
            if (!isnan(val_loss)) printf(" | Val loss: %.6f", val_loss);
            printf(" | ETA: %.0f min\n", eta);
        }
    } while (steps < max_steps);

    // final test metric on batches validation never used
    MPI_Barrier(MPI_COMM_WORLD);
    test_start = time_seconds();
    local_test_loss = test_loss(&model, &val_loader, B, my_rank);
    cuda_sync("test");
    MPI_Allreduce(&local_test_loss, &final_test_loss, 1, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
    final_test_loss /= num_procs;
    test_time = time_seconds() - test_start;

    if (my_rank == MASTER) {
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
    }
    status = EXIT_SUCCESS;
cleanup:
    if (csv) fclose(csv);
    if (grads_host) cudaFreeHost(grads_host);
    dataloader_free(&loader);
    dataloader_free(&val_loader);
    adamw_free(&optimizer);
    model_free_cuda(&model);
    MPI_Finalize();
    return status;
}
