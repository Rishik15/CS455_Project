#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <mpi.h>

#include "checkpoint.h"
#include "config.h"
#include "dataloader.h"
#include "eval.h"
#include "metrics.h"
#include "model.h"
#include "optimizer.h"
#include "utils.h"

#define MASTER 0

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

int main(int argc, char **argv) {
    /*
     * Initial training settings
     */
    const int max_steps = 500;
    const int B = 32, T = 256;
    const float learning_rate = 0.001f;
    const uint64_t seed = 0xbad;
    const float weight_decay = 0.01f, epsilon = 1e-8f;
    int status = EXIT_FAILURE;
    FILE *csv = NULL;


    /*
     * Set Up the MPI communication world for the training
     */
    int my_rank, num_procs;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &num_procs);
    setvbuf(stdout, NULL, _IOLBF, 0);
    int exit_early = 0;

    if (B%num_procs != 0) {
        if (my_rank == MASTER) {
            fprintf(stderr, "Could not evenly split batches\n");
        }
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    int local_B = B/num_procs; //split the batches evenly through the available process

    char run_dir[128], checkpoint_path[160], vocab_path[160], merges_path[160];
    time_t started_at = time(NULL);
    struct tm local_start;
    if (my_rank == MASTER) {
        if (started_at == (time_t)-1 || !localtime_r(&started_at, &local_start) ||
            !strftime(run_dir, sizeof(run_dir),
                      "checkpoints/mpi-%Y%m%d-%H%M%S-XXXXXX", &local_start)) {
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
        csv = metrics_open("mpi", run_dir, num_procs);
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
    // every rank builds the same weights from the seed, but box2's math library differs from the
    // other nodes', so use rank 0's weights everywhere to be sure all ranks start identical
    MPI_Bcast(model.params_memory, (int)model.num_parameters, MPI_FLOAT, MASTER, MPI_COMM_WORLD);
    AdamW optimizer = {0};
    adamw_init(&optimizer, model.num_parameters, weight_decay, epsilon);
    DataLoader loader = {0};
    dataloader_init(&loader, "data/train.bin", local_B, T);
    DataLoader val_loader = {0};
    dataloader_init(&val_loader, "data/val.bin", local_B, T);

    if (my_rank == MASTER) {
        gpt_print_summary(&model);
        printf("Training: B=%d T=%d lr=%g tokens=%zu budget=%d steps, validation every %d steps\n",
               B, T, learning_rate, loader.num_tokens, max_steps, VAL_EVERY);
    }

    int steps = 0, val_runs = 0;
    float loss = 0, val_loss = 0;
    double train_time = 0, val_time = 0;  // validation is timed separately from training
    int flag;
    int local_flag;

    do {
        local_flag = 0;
        flag = 0;
        MPI_Barrier(MPI_COMM_WORLD);
        double step_start = time_seconds();
        dataloader_next_MPI(&loader, B, my_rank);
        loss = gpt_forward(&model, loader.inputs, loader.targets, local_B, T);

        if (!isfinite(loss)) {
            local_flag = 1;
        }

        //sync cleanups if one were to happen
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

        MPI_Allreduce(MPI_IN_PLACE, model.grads_memory, model.num_parameters, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
        for (size_t i=0; i<model.num_parameters; i++) {model.grads_memory[i] /= num_procs;}

        adamw_update(&optimizer, model.grads_memory, model.params_memory, learning_rate);

        steps++;
        train_time += time_seconds() - step_start;

        // validate every VAL_EVERY steps and after the last step. steps is the same on every
        // rank, so all ranks take this branch together. Each rank evaluates its share of the
        // same batches serial uses.
        val_loss = NAN;
        if (steps % VAL_EVERY == 0 || steps == max_steps) {
            MPI_Barrier(MPI_COMM_WORLD);
            double val_start = time_seconds();
            float local_val_loss = eval_loss(&model, &val_loader, VAL_BATCHES, B, my_rank);
            MPI_Allreduce(&local_val_loss, &val_loss, 1, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
            val_loss /= num_procs;
            val_time += time_seconds() - val_start;
            val_runs++;
        }

        if (my_rank == MASTER) {
            metrics_write(csv, steps, (double)steps * B * T, loader.num_tokens,
                          loss, val_loss, NAN, train_time, val_time);
            printf("Step %d | Loss: %.6f | Train time: %.3fs", steps, loss, train_time);
            if (!isnan(val_loss)) printf(" | Val loss: %.6f", val_loss);
            printf("\n");
        }

    } while (steps<max_steps);

    // final test metric on batches validation never used.
    // It must run on every rank before the MASTER-only block below, which can goto cleanup.
    MPI_Barrier(MPI_COMM_WORLD);
    double test_start = time_seconds();
    float local_test_loss = test_loss(&model, &val_loader, B, my_rank);
    float final_test_loss = 0;
    MPI_Allreduce(&local_test_loss, &final_test_loss, 1, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
    final_test_loss /= num_procs;
    double test_time = time_seconds() - test_start;

    if (my_rank == MASTER) {
        for (size_t i = 0; i < model.num_parameters; i++) {
            if (!isfinite(model.params_memory[i])) {
                fprintf(stderr, "Non-finite parameter after update; checkpoint not saved.\n");
                goto cleanup;
            }
        }
        if (checkpoint_save(checkpoint_path, &model)) goto cleanup;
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
    dataloader_free(&loader);
    dataloader_free(&val_loader);
    adamw_free(&optimizer);
    gpt_free(&model);
    MPI_Finalize();
    return status;
}
