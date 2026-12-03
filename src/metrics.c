#include <math.h>
#include <string.h>
#include <sys/stat.h>
#include "metrics.h"

static int metrics_procs = 1;  // one metrics file per program, so a file-level value is enough

FILE *metrics_open(const char *method, const char *run_dir, int procs) {
    char folder[128], path[256];
    mkdir("data/metrics", 0755);  // fine if they already exist, fopen below reports real problems
    snprintf(folder, sizeof(folder), "data/metrics/%s", method);
    mkdir(folder, 0755);
    const char *name = strrchr(run_dir, '/');
    name = name ? name + 1 : run_dir;
    snprintf(path, sizeof(path), "%s/%s.csv", folder, name);
    FILE *f = fopen(path, "w");
    if (f == NULL) return NULL;
    metrics_procs = procs;
    fprintf(f, "step,epoch,train_loss,val_loss,test_loss,train_time_s,val_time_s,epochs_per_s,tokens_per_s,procs\n");
    return f;
}

void metrics_write(FILE *f, int step, double tokens_seen, size_t num_tokens,
                   float train_loss, float val_loss, float test_loss,
                   double train_time, double val_time) {
    double epoch = tokens_seen / num_tokens;
    fprintf(f, "%d,%.6f,%.6f,", step, epoch, train_loss);
    if (isnan(val_loss)) fprintf(f, ",");
    else fprintf(f, "%.6f,", val_loss);
    if (isnan(test_loss)) fprintf(f, ",");
    else fprintf(f, "%.6f,", test_loss);
    fprintf(f, "%.3f,%.3f,%.6f,%.1f,%d\n", train_time, val_time,
            epoch / train_time, tokens_seen / train_time, metrics_procs);
    fflush(f);
}
