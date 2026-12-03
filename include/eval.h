/*
 * eval.h
 * Validation loss: the mean loss over a fixed set of batches from val.bin,
 * using forward passes only, so the weights are not changed. Every version
 * evaluates the same batches, so their final validation losses can be compared.
 */
#ifndef EVAL_H
#define EVAL_H

#include "dataloader.h"
#include "model.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Batches in each validation, the same in every version. */
#define VAL_BATCHES 20

/* Validate every VAL_EVERY steps and after the last step. Each validation costs
 * about as much as several training steps, so validating every step would make
 * a run many times longer. */
#define VAL_EVERY 50

/* Batches of the final test, taken from val.bin right after the VAL_BATCHES used for validation. */
#define TEST_BATCHES 20

/*
 * Moves val back to the start of the file and returns the mean loss over its
 * first `batches` batches. total_B is the batch size over all ranks; each rank
 * evaluates its share of every batch, like dataloader_next_MPI in training.
 * Serial passes total_B = B and rank = 0. val must be built with the batch
 * size the model was built for (B, or local_B under MPI).
 */
float eval_loss(GPT *model, DataLoader *val, int batches, int total_B, int rank);

/*
 * Same as eval_loss, but over the TEST_BATCHES batches that come after the
 * first VAL_BATCHES of val.bin. Those tokens are never used for
 * validation, so this is the final test metric.
 */
float test_loss(GPT *model, DataLoader *val, int total_B, int rank);

#ifdef __cplusplus
}
#endif

#endif
