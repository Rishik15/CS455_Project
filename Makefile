CC = gcc
MPICC = mpicc
# -O3 for every version, so the serial baseline isn't made artificially slow (no -ffast-math: it breaks the NaN checks)
CFLAGS = -Wall -Wextra -O3 -Iinclude
LDFLAGS = -lm
# the Quadro M2000M is compute capability 5.0; nvcc 12 builds for 5.2 by default, which this GPU can't run
NVCCFLAGS = -O3 -arch=sm_50 -Wno-deprecated-gpu-targets -Iinclude

SERIAL_SRCS = \
    train/train_serial.c \
    src/model.c \
    src/optimizer.c \
    src/utils.c \
    src/cpu/attention.c \
    src/cpu/encoder.c \
    src/cpu/gelu.c \
    src/cpu/layernorm.c \
    src/cpu/matmul.c \
    src/cpu/residual.c \
    src/cpu/crossentropy.c \
    src/cpu/memory.c \
    src/dataloader.c \
    src/checkpoint.c \
    src/eval.c \
    src/metrics.c

MPI_SRCS = \
	train/train_mpi.c \
    src/model.c \
    src/optimizer.c \
    src/utils.c \
    src/cpu/attention.c \
    src/cpu/encoder.c \
    src/cpu/gelu.c \
    src/cpu/layernorm.c \
    src/cpu/matmul.c \
    src/cpu/residual.c \
    src/cpu/crossentropy.c \
    src/cpu/memory.c \
    src/dataloader.c \
    src/checkpoint.c \
    src/eval.c \
    src/metrics.c

# the CUDA trainers #include src/cuda/*.cu (the ops, memory ops and AdamW) themselves
GPU_SRCS = \
    src/model.c \
    src/utils.c \
    src/dataloader.c \
    src/checkpoint.c \
    src/eval.c \
    src/metrics.c



train_serial: $(SERIAL_SRCS)
	$(CC) $(CFLAGS) $(SERIAL_SRCS) -o train_serial $(LDFLAGS)

prep_data: tools/prep_data.c tools/pretokenize.c tools/bpe_train.c src/utils.c
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

test_checkpoint: tests/test_checkpoint.c $(filter-out train/train_serial.c,$(SERIAL_SRCS))
	$(CC) $(CFLAGS) $^ -o /tmp/cs455-test-checkpoint $(LDFLAGS)
	/tmp/cs455-test-checkpoint

generate: sample/generate.c $(filter-out train/train_serial.c,$(SERIAL_SRCS))
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

train_mpi: $(MPI_SRCS)
	$(MPICC) $(CFLAGS) $(MPI_SRCS) -o train_mpi $(LDFLAGS)

train_cuda: train/train_cuda.cu $(GPU_SRCS)
	$(CC) $(CFLAGS) -c $(GPU_SRCS)
	nvcc $(NVCCFLAGS) train/train_cuda.cu $(notdir $(GPU_SRCS:.c=.o)) -o train_cuda $(LDFLAGS)

train_mpi_cuda: train/train_mpi_cuda.cu $(GPU_SRCS)
	$(CC) $(CFLAGS) -c $(GPU_SRCS)
	nvcc $(NVCCFLAGS) -ccbin mpicxx train/train_mpi_cuda.cu $(notdir $(GPU_SRCS:.c=.o)) -o train_mpi_cuda $(LDFLAGS)


.PHONY: train_serial prep_data test_checkpoint generate train_mpi train_cuda train_mpi_cuda
