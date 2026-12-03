/*
 * metrics.h
 * Writes one CSV file per run in data/metrics/<method>/, with the same columns in
 * every version (serial, MPI, CUDA) so their runs can be compared.
 * One row per step, then a last row that repeats the final step with
 * test_loss filled in. val_loss is empty on steps without a validation.
 * procs is the number of processes (MPI ranks, or GPUs for MPI+CUDA), so runs
 * with different process counts can be told apart for speedup graphs.
 */
#ifndef METRICS_H
#define METRICS_H

#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Creates data/metrics/<method>/<run name>.csv and writes the header line.
 * method is "serial", "mpi", "cuda" or "mpi-cuda"; run_dir is the checkpoint
 * folder, e.g. "checkpoints/serial-2026..."; procs is written on every row.
 * Returns the open file, or NULL if it could not be created.
 */
FILE *metrics_open(const char *method, const char *run_dir, int procs);

/*
 * Writes one row and flushes it. tokens_seen is the number of training
 * tokens used so far and num_tokens the size of train.bin, so
 * epoch = tokens_seen / num_tokens. train_time and val_time are the totals so
 * far in seconds. Pass val_loss or test_loss = NAN to leave it empty.
 */
void metrics_write(FILE *f, int step, double tokens_seen, size_t num_tokens,
                   float train_loss, float val_loss, float test_loss,
                   double train_time, double val_time);

#ifdef __cplusplus
}
#endif

#endif
