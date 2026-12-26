"""Rysunki do sprawozdania na podstawie masek i zapisanej ewaluacji."""

import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from mask_windows import FRAME_SIZE, FRAME_STEP, WINDOW_SIZE, WINDOW_STEP


def plot_example(data_dir, destination, clip):
    with ZipFile(data_dir / "label.zip") as archive:
        csv_data = archive.read(f"label/{clip}.csv").decode("utf-8-sig")
    labels = {int(row[0]): int(row[2]) for row in csv.reader(io.StringIO(csv_data))}
    starts = [
        start for start in range(1, max(labels) - WINDOW_SIZE + 2, WINDOW_STEP)
        if all(labels.get(i) == 13 for i in range(start, start + WINDOW_SIZE))
    ]
    if not starts:
        raise ValueError(f"Nie znaleziono przykładowego okna klasy 13 w nagraniu.")
    frames_by_number = {}
    with ZipFile(data_dir / "mask_025.zip") as archive:
        for start in starts:
            for i in range(start, start + WINDOW_SIZE, FRAME_STEP):
                if i not in frames_by_number:
                    path = f"mask_025/{clip}/{i:05d}_mask.png"
                    with Image.open(io.BytesIO(archive.read(path))) as frame:
                        frame = frame.convert("L").resize(FRAME_SIZE[::-1], Image.Resampling.NEAREST)
                        frames_by_number[i] = np.asarray(frame) > 127

    def movement(start):
        numbers = range(start, start + WINDOW_SIZE, FRAME_STEP)
        return sum(np.count_nonzero(frames_by_number[i] != frames_by_number[start]) for i in numbers)

    start = max(starts, key=movement)
    frames = range(start, start + WINDOW_SIZE, FRAME_STEP)
    fig, axes = plt.subplots(1, len(frames), figsize=(10, 1.55), layout="constrained")
    for ax, frame in zip(axes, frames, strict=True):
        ax.imshow(frames_by_number[frame], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(str(frame), fontsize=9)
        ax.axis("off")
    fig.savefig(destination, dpi=190)
    plt.close(fig)
    print(f"Przykład: klasa 13, klatki {start}–{start + WINDOW_SIZE - 1}")


def plot_history(history, destination):
    epochs = [point["epoch"] for point in history]
    best = max(history, key=lambda point: point["validation_macro_f1"])
    fig, ax = plt.subplots(figsize=(6.1, 2.45), layout="constrained")
    ax.plot(epochs, [point["train_macro_f1"] for point in history], label="Trening", color="#354f6d")
    ax.plot(epochs, [point["validation_macro_f1"] for point in history], label="Walidacja", color="#ab4f36")
    ax.scatter(best["epoch"], best["validation_macro_f1"], color="#ab4f36", zorder=3)
    ax.set(xlabel="Epoka", ylabel="Macro-F1", xticks=range(2, max(epochs) + 1, 2))
    ax.legend(loc="lower right", frameon=False)
    ax.grid(axis="y", alpha=0.2)
    fig.savefig(destination, dpi=190)
    plt.close(fig)


def plot_confusion(metrics, destination):
    matrix = np.array(metrics["confusion_matrix"])
    fractions = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    indices = range(matrix.shape[0])
    fig, ax = plt.subplots(figsize=(6.4, 5.3), layout="constrained")
    pixels = ax.imshow(fractions, vmin=0, vmax=1, cmap="Blues")
    for i in indices:
        for j in indices:
            value = fractions[i, j]
            if value >= 0.045 or i == j:
                ax.text(j, i, f"{100 * value:.0f}", ha="center", va="center",
                        color="white" if value > 0.58 else "#172b3b", fontsize=7)
    ax.set(xlabel="Klasa przewidziana", ylabel="Klasa rzeczywista", xticks=indices, yticks=indices)
    ax.tick_params(length=0, labelsize=8)
    bar = fig.colorbar(pixels, ax=ax, shrink=0.84, pad=0.025)
    bar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0], labels=["0%", "25%", "50%", "75%", "100%"])
    fig.savefig(destination, dpi=185)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--clip", help="Optional local recording name for the class 13 mask example.")
    args = parser.parse_args()
    figures = args.output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    if args.clip:
        plot_example(args.data_dir, figures / "window.png", args.clip)
    history = json.loads((args.output / "history.json").read_text(encoding="utf-8"))
    metrics = json.loads((args.output / "test_metrics.json").read_text(encoding="utf-8"))
    plot_history(history, figures / "history.png")
    plot_confusion(metrics, figures / "confusion.png")


if __name__ == "__main__":
    main()
