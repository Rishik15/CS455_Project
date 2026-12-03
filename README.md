# CS455 Project

A small language model written from scratch in C. It learns to write short children's stories by reading the TinyStories dataset and predicting the next piece of text.

The project aims to compare training on one CPU, across machines with MPI, on one GPU with CUDA, and across machines with GPUs (MPI + CUDA).

## Install dependencies (Fedora)

```sh
sudo dnf install gcc make glibc-devel curl
```
## Download TinyStories (from the repository root)

```sh
mkdir -p data
test -s data/TinyStories-train.txt || curl -fL --retry 3 \
  https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-train.txt \
  -o data/TinyStories-train.txt
test -s data/TinyStories-valid.txt || curl -fL --retry 3 \
  https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt \
  -o data/TinyStories-valid.txt
```

## Preprocess data

```sh
make prep_data
./prep_data
```

## Train

One command builds, trains and plots any version (batch 32, sequence 256, 500 steps):

```sh
./run.sh serial      # or: cuda, mpi, mpi-cuda
```

MPI runs take `NP=<ranks>` and `HOSTFILE=<path>`. `mpi-cuda` puts one rank on each machine.
On the cluster, build and launch from box2 (nvcc only works there) and list box2 first in the hostfile:

```sh
NP=4 HOSTFILE=~/hosts.4 ./run.sh mpi-cuda
```

Each run writes a CSV to `data/metrics/<version>/` and graphs to `data/plots/`.

Each run automatically creates `checkpoints/serial-YYYYMMDD-HHMMSS-XXXXXX/`
using its local start date and time, with a unique suffix to prevent collisions.
Weights are saved there when training finishes, alongside the tokenizer files.
The directory is printed at startup; previous runs are preserved.

To generate text, pass the printed run directory:

```sh
make generate
./generate checkpoints/serial-YYYYMMDD-HHMMSS-XXXXXX 128
```
