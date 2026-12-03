#include "eval.h"

float eval_loss(GPT *model, DataLoader *val, int batches, int total_B, int rank) {
    double sum = 0.0;
    dataloader_reset(val);
    for (int i = 0; i < batches; i++) {
        dataloader_next_MPI(val, total_B, rank);
        sum += gpt_forward(model, val->inputs, val->targets, val->B, val->T);
    }
    return (float)(sum / batches);
}

float test_loss(GPT *model, DataLoader *val, int total_B, int rank) {
    double sum = 0.0;
    dataloader_reset(val);
    for (int i = 0; i < VAL_BATCHES; i++) {
        dataloader_next_MPI(val, total_B, rank);  // skip the validation batches
    }
    for (int i = 0; i < TEST_BATCHES; i++) {
        dataloader_next_MPI(val, total_B, rank);
        sum += gpt_forward(model, val->inputs, val->targets, val->B, val->T);
    }
    return (float)(sum / TEST_BATCHES);
}
