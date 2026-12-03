#!/bin/sh
# run.sh
# One command for every training version: downloads and preps the data if
# needed, builds, trains, and plots the results (data/metrics -> data/plots).
# Usage: ./run.sh serial|cuda|mpi|mpi-cuda
# MPI modes: NP=<ranks> (default 2, must divide the batch size 32) and
# HOSTFILE=<path> (default: all ranks on this machine).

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

case "$mode" in
    serial)   make train_serial && ./train_serial ;;
    cuda)     make train_cuda && ./train_cuda ;;
    mpi)      make train_mpi && mpirun ${HOSTFILE:+--hostfile "$HOSTFILE"} -np "$np" ./train_mpi ;;
    mpi-cuda) make train_mpi_cuda && mpirun ${HOSTFILE:+--hostfile "$HOSTFILE"} -np "$np" ./train_mpi_cuda ;;
esac

[ -x .venv/bin/python ] || { python3 -m venv .venv && .venv/bin/pip install -q matplotlib; }
.venv/bin/python tools/plot_metrics.py
