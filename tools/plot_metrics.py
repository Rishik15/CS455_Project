"""
plot_metrics.py
Plots the CSV files written by the trainers (data/metrics/<method>/*.csv).
Usage: python3 tools/plot_metrics.py [file.csv ...]   (default: every CSV)
Writes one image per run to data/plots/<method>/<run>.png, and data/plots/compare.png
with the newest run of each method and process count side by side. Prints each run's
test loss and speed. Validation loss is only logged every few steps, so its lines
use just the steps that have it.
"""
import csv
import glob
import os
import sys

import matplotlib.pyplot as plt


def read_run(path):
    """Returns the rows of one metrics CSV as a list of dicts."""
    with open(path) as f:
        return list(csv.DictReader(f))


def column(rows, name):
    """Returns one CSV column as a list of floats."""
    return [float(r[name]) for r in rows]


def validated(rows):
    """Returns the rows that have a validation loss (it is logged every few steps)."""
    return [r for r in rows if r["val_loss"]]


def procs(row):
    """Number of processes of a run; CSVs from before the procs column count as 1."""
    return int(row.get("procs") or 1)


def finished(rows):
    """True if the run reached its final row, the one with the test loss."""
    return bool(rows) and bool(rows[-1]["test_loss"])


def plot_run(path):
    """Draws the three graphs of one run, saves them, and prints its summary."""
    method = os.path.basename(os.path.dirname(path))
    name = os.path.basename(path)[:-4]
    rows = read_run(path)
    if not finished(rows):
        print(f"{method}/{name}: skipped, the run did not finish")
        return
    steps, last = rows[:-1], rows[-1]  # the last row repeats the final step and holds the test loss
    epoch, time = column(steps, "epoch"), column(steps, "train_time_s")
    val = validated(steps)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(epoch, column(steps, "train_loss"), label="train loss")
    axes[0].plot(column(val, "epoch"), column(val, "val_loss"), marker="o", label="validation loss")
    axes[0].set(title="Loss vs epoch", xlabel="epoch", ylabel="loss")
    axes[0].legend()
    axes[1].plot(time, epoch)
    axes[1].set(title="Epochs completed vs training time", xlabel="training time (s)", ylabel="epoch")
    axes[2].plot(column(val, "train_time_s"), column(val, "val_loss"), marker="o")
    axes[2].set(title="Validation loss vs training time", xlabel="training time (s)", ylabel="validation loss")
    fig.suptitle(f"{method}: {name} (test loss {float(last['test_loss']):.4f})")
    fig.tight_layout()
    os.makedirs(f"data/plots/{method}", exist_ok=True)
    fig.savefig(f"data/plots/{method}/{name}.png", dpi=120)
    plt.close(fig)
    print(f"{method}/{name}: {procs(last)} procs, test loss {last['test_loss']}, "
          f"train time {last['train_time_s']}s, {last['tokens_per_s']} tokens/s, "
          f"{last['epochs_per_s']} epochs/s")


def plot_compare(paths):
    """Draws the newest run of each method and process count on the same graphs and saves them."""
    newest = {}
    for path in sorted(paths, key=os.path.getmtime):
        rows = read_run(path)
        if not finished(rows):
            continue
        method = os.path.basename(os.path.dirname(path))
        n = procs(rows[-1])
        label = method if n == 1 else f"{method} x{n}"
        newest[label] = path
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for label, path in newest.items():
        steps = read_run(path)[:-1]
        epoch, time = column(steps, "epoch"), column(steps, "train_time_s")
        val = validated(steps)
        axes[0].plot(column(val, "epoch"), column(val, "val_loss"), marker="o", label=label)
        axes[1].plot(time, epoch, label=label)
        axes[2].plot(column(val, "train_time_s"), column(val, "val_loss"), marker="o", label=label)
    axes[0].set(title="Validation loss vs epoch", xlabel="epoch", ylabel="validation loss")
    axes[1].set(title="Epochs completed vs training time", xlabel="training time (s)", ylabel="epoch")
    axes[2].set(title="Validation loss vs training time", xlabel="training time (s)", ylabel="validation loss")
    axes[0].legend()
    fig.suptitle("Comparison of training methods (newest run of each method and process count)")
    fig.tight_layout()
    fig.savefig("data/plots/compare.png", dpi=120)
    plt.close(fig)


def main():
    paths = sys.argv[1:] or sorted(glob.glob("data/metrics/*/*.csv"))
    if not paths:
        sys.exit("no CSV files found in data/metrics")
    for path in paths:
        plot_run(path)
    plot_compare(paths)
    print("saved plots in data/plots")


main()
