#!/bin/sh
# run.sh
# One command for every training version: downloads and preps the data if
# needed, builds, trains, and plots the results (data/metrics -> data/plots).
# Usage: ./run.sh serial|cuda|mpi|mpi-cuda
# MPI modes: NP=<ranks> (default 2, must divide the batch size 32) and
# HOSTFILE=<path> (default: all ranks on this machine).
#   mpi:      MAP_BY=node spreads the ranks across machines; by default mpirun
#             fills each machine's slots first.
#   mpi-cuda: always one rank per machine (--map-by node), since each laptop has one GPU.
# On the cluster: build and launch from box2 (nvcc only works there), and list
# box2 first in the hostfile. Rank 0 runs on the first host and writes the
# metrics and checkpoint, so they then end up on the machine that plots them.

set -e
cd "$(dirname "$0")"
mode=$1
np=${NP:-2}
url=https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main

case "$mode" in
    serial|cuda|mpi|mpi-cuda) ;;
    *) echo "Usage: $0 serial|cuda|mpi|mpi-cuda" >&2; exit 1 ;;
esac

if [ ! -s data/train.bin ] || [ ! -s data/val.bin ] || [ ! -s data/vocab.bin ] || [ ! -s data/merges.bin ]; then
    mkdir -p data
    for f in train valid; do
        test -s data/TinyStories-$f.txt || curl -fL --retry 3 "$url/TinyStories-$f.txt" -o data/TinyStories-$f.txt
    done
    make prep_data
    ./prep_data
fi

# mpirun only starts the program on the other hosts; it does not copy anything.
# Copy the program and the token files to the same folder on every host in HOSTFILE.
deploy() {
    [ -n "$HOSTFILE" ] || return 0
    for host in $(awk '!/^#/ && NF {print $1}' "$HOSTFILE"); do
        ssh "$host" "mkdir -p '$PWD/data'"
        rsync -a "$1" "$host:$PWD/"
        rsync -a data/train.bin data/val.bin data/vocab.bin data/merges.bin "$host:$PWD/data/"
    done
}

case "$mode" in
    serial)   make train_serial && ./train_serial ;;
    cuda)     make train_cuda && ./train_cuda ;;
    mpi)      make train_mpi && deploy train_mpi &&
              mpirun ${HOSTFILE:+--hostfile "$HOSTFILE"} ${MAP_BY:+--map-by "$MAP_BY"} -np "$np" "$PWD/train_mpi" ;;
    mpi-cuda) make train_mpi_cuda && deploy train_mpi_cuda &&
              mpirun ${HOSTFILE:+--hostfile "$HOSTFILE"} --map-by node -np "$np" "$PWD/train_mpi_cuda" ;;
esac

[ -x .venv/bin/python ] || { python3 -m venv .venv && .venv/bin/pip install -q matplotlib; }
.venv/bin/python tools/plot_metrics.py
