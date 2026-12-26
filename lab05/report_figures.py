"""Rysunki sprawozdania z zapisanych wyników i jednego okna uczącego."""

import argparse
import json
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pose_windows import CLASSES, EDGES, make_windows, read_recording


def skeletons(data, metrics, output):
    settings = metrics["config"]
    filename = metrics["splits"]["train"]["recordings"][0]
    with zipfile.ZipFile(data) as archive:
        frames, xy, valid, labels = read_recording(archive, filename)
    class_id = 12
    _, _, first = next(window for window in make_windows(frames, xy, valid, labels,
                        settings["window"], settings["stride"]) if window[1] == class_id - 1)
    start = int(np.searchsorted(frames, first))
    positions = np.linspace(start, start + settings["window"] - 1, num=4, dtype=int)
    sequence, detected = xy[positions], valid[positions]
    lower = sequence[detected].min(axis=0) - 0.035
    upper = sequence[detected].max(axis=0) + 0.035
    fig, axes = plt.subplots(1, len(positions), figsize=(6.3, 1.65), constrained_layout=True)
    for axis, points, mask, frame in zip(axes, sequence, detected, frames[positions], strict=True):
        for a, b in EDGES:
            if mask[a] and mask[b]:
                axis.plot(points[[a, b], 0], points[[a, b], 1], color="#315679", linewidth=1.5)
        axis.scatter(*points[mask].T, color="#9c3e30", s=10, zorder=2)
        axis.set(xlim=(lower[0], upper[0]), ylim=(upper[1], lower[1]), aspect="equal", title=f"Klatka {frame}")
        axis.set_axis_off()
    fig.savefig(output / "szkielet.png", dpi=240)
    plt.close(fig)
    print(f"Rysunek szkieletu: {filename}, klasa {class_id}, klatki {frames[positions].tolist()}")


def learning_curves(metrics, output):
    history = metrics["history"]
    epochs = [point["epoch"] for point in history]
    best = metrics["best_epoch"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.3, 2.45), constrained_layout=True)
    left.plot(epochs, [point["train_loss"] for point in history], color="#315679", marker=".")
    left.set(xlabel="Epoka", ylabel="Strata treningowa")
    right.plot(epochs, [point["validation_accuracy"] for point in history], color="#315679", label="Accuracy")
    right.plot(epochs, [point["validation_macro_f1"] for point in history], color="#9c3e30", label="Macro-F1")
    right.axvline(best, color="0.30", linestyle="--", linewidth=1, label=f"Wybrana epoka ({best})")
    right.set(xlabel="Epoka", ylabel="Metryki walidacyjne", ylim=(0, 1.04))
    right.legend(loc="lower right", fontsize=8)
    for axis in (left, right):
        axis.grid(alpha=0.25)
    fig.savefig(output / "uczenie.png", dpi=240)
    plt.close(fig)


def confusion_matrix(metrics, output):
    counts = np.asarray(metrics["test"]["confusion"])
    recall = counts / counts.sum(axis=1, keepdims=True)
    fig, axis = plt.subplots(figsize=(4.8, 4.25), constrained_layout=True)
    image = axis.imshow(100 * recall, cmap="Blues", vmin=0, vmax=100, interpolation="nearest")
    ticks = range(len(CLASSES))
    axis.set(xticks=ticks, yticks=ticks, xticklabels=CLASSES, yticklabels=CLASSES,
             xlabel="Klasa przewidziana", ylabel="Klasa rzeczywista")
    axis.tick_params(labelsize=8, length=0)
    for i, j in np.argwhere(counts > 0):
        axis.text(j, i, str(counts[i, j]), ha="center", va="center", fontsize=7,
                  color="white" if recall[i, j] > 0.6 else "black")
    fig.colorbar(image, ax=axis, label="Udział w wierszu (%)", shrink=0.8)
    fig.savefig(output / "pomylki.png", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).with_name("yolo_data_csv.zip"))
    parser.add_argument("--metrics", type=Path, default=Path("output/metrics.json"))
    parser.add_argument("--output", type=Path, default=Path("output/figures"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    skeletons(args.data, metrics, args.output)
    learning_curves(metrics, args.output)
    confusion_matrix(metrics, args.output)
