"""
plot_metrics.py
Plots the CSV files written by the trainers (data/metrics/<method>/*.csv).
Usage: python3 tools/plot_metrics.py [file.csv ...]   (default: every CSV)
Writes one image per run to data/plots/<method>/<run>.png, and data/plots/compare.png
with the newest run of each method side by side. Prints each run's test loss and speed.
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


def plot_run(path):
    """Draws the three graphs of one run, saves them, and prints its summary."""
    method = os.path.basename(os.path.dirname(path))
    name = os.path.basename(path)[:-4]
    rows = read_run(path)
    steps, last = rows[:-1], rows[-1]  # the last row repeats the final step and holds the test loss
    if not last["test_loss"]:
        print(f"{method}/{name}: skipped, the run did not finish")
        return
    epoch, time = column(steps, "epoch"), column(steps, "train_time_s")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(epoch, column(steps, "train_loss"), label="train loss")
    axes[0].plot(epoch, column(steps, "val_loss"), label="validation loss")
    axes[0].set(title="Loss vs epoch", xlabel="epoch", ylabel="loss")
    axes[0].legend()
    axes[1].plot(time, epoch)
    axes[1].set(title="Epochs completed vs training time", xlabel="training time (s)", ylabel="epoch")
    axes[2].plot(time, column(steps, "val_loss"))
    axes[2].set(title="Validation loss vs training time", xlabel="training time (s)", ylabel="validation loss")
    fig.suptitle(f"{method}: {name} (test loss {float(last['test_loss']):.4f})")
    fig.tight_layout()
    os.makedirs(f"data/plots/{method}", exist_ok=True)
    fig.savefig(f"data/plots/{method}/{name}.png", dpi=120)
    plt.close(fig)
    print(f"{method}/{name}: test loss {last['test_loss']}, train time {last['train_time_s']}s, "
          f"{last['tokens_per_s']} tokens/s, {last['epochs_per_s']} epochs/s")


def plot_compare(paths):
    """Draws the newest run of each method on the same graphs and saves them."""
    newest = {}
    for path in sorted(paths, key=os.path.getmtime):
        if not read_run(path)[-1]["test_loss"]:
            continue
        newest[os.path.basename(os.path.dirname(path))] = path
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for method, path in newest.items():
        steps = read_run(path)[:-1]
        epoch, time, val = column(steps, "epoch"), column(steps, "train_time_s"), column(steps, "val_loss")
        axes[0].plot(epoch, val, label=method)
        axes[1].plot(time, epoch, label=method)
        axes[2].plot(time, val, label=method)
    axes[0].set(title="Validation loss vs epoch", xlabel="epoch", ylabel="validation loss")
    axes[1].set(title="Epochs completed vs training time", xlabel="training time (s)", ylabel="epoch")
    axes[2].set(title="Validation loss vs training time", xlabel="training time (s)", ylabel="validation loss")
    axes[0].legend()
    fig.suptitle("Comparison of training methods (newest run of each)")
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
