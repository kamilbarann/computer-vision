"""Evaluate the saved STSA-Net checkpoint on its recording-level validation set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from pose_data import JOINT_NAMES, build_datasets
from STSANet import STSANet

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


PROJECT_DIR = Path(__file__).resolve().parent
LABEL_IDS = list(range(1, 17))


def plot_history(history: dict, best_epoch: int, output: Path) -> None:
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.45), layout="constrained")
    for ax, metric, ylabel in zip(axes, ("loss", "accuracy"), ("Strata", "Trafność [%]")):
        factor = 100 if metric == "accuracy" else 1
        for split, label in (("train", "Trening"), ("val", "Walidacja")):
            ax.plot(epochs, np.asarray(history[f"{split}_{metric}"]) * factor, label=label)
        ax.axvline(best_epoch, color="0.45", linestyle="--", linewidth=0.8)
        ax.set(xlabel="Epoka", ylabel=ylabel)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.grid(alpha=0.24)
    axes[0].legend(fontsize=8, loc="upper right")
    fig.savefig(output, dpi=220)
    plt.close(fig)


def plot_confusion(confusion: np.ndarray, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5.2), layout="constrained")
    image = ax.imshow(confusion, cmap="Blues")
    ax.set(
        xlabel="Przewidziana klasa", ylabel="Rzeczywista klasa",
        xticks=np.arange(len(LABEL_IDS)), xticklabels=LABEL_IDS,
        yticks=np.arange(len(LABEL_IDS)), yticklabels=LABEL_IDS,
    )
    ax.tick_params(axis="both", labelsize=8, length=0)
    for row, col in np.argwhere(confusion):
        value = confusion[row, col]
        color = "white" if image.norm(value) > 0.55 else "#172b42"
        ax.text(col, row, str(value), ha="center", va="center", color=color, fontsize=7)
    fig.colorbar(image, ax=ax, shrink=0.87, label="Liczba okien")
    fig.savefig(output, dpi=220)
    plt.close(fig)


def evaluate(checkpoint_path: Path, data_dir: Path, output_dir: Path) -> dict:
    torch.set_num_threads(min(2, torch.get_num_threads()))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["smoke_test"]:
        raise ValueError("Podaj checkpoint z pełnego treningu.")
    if checkpoint["joint_names"] != list(JOINT_NAMES) or checkpoint["label_ids"] != LABEL_IDS:
        raise ValueError("Kolejność stawów lub etykiet nie zgadza się z checkpointem.")

    model_config = checkpoint["model_config"]
    training, validation = build_datasets(
        data_dir, window=model_config["T"], stride=checkpoint["stride"], seed=checkpoint["seed"],
    )
    for dataset, key in ((training, "train_recordings"), (validation, "validation_recordings")):
        if sorted(recording.path.name for recording in dataset.recordings) != checkpoint[key]:
            raise ValueError(f"Podział na nagrania nie zgadza się z polem {key} w checkpoincie.")

    model = STSANet(**model_config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    confusion = np.zeros((len(LABEL_IDS), len(LABEL_IDS)), dtype=np.int64)
    recording_correct = np.zeros(len(validation.recordings), dtype=np.int64)
    recording_total = np.bincount(validation.indices[:, 0], minlength=len(validation.recordings))
    loss_sum = 0.0
    offset = 0
    loader = DataLoader(validation, batch_size=checkpoint["batch_size"], shuffle=False)
    with torch.inference_mode():
        for inputs, targets in loader:
            logits = model(inputs)
            predicted = logits.argmax(dim=1)
            loss_sum += F.cross_entropy(logits, targets, reduction="sum").item()
            np.add.at(confusion, (targets.numpy(), predicted.numpy()), 1)
            recording_indices = validation.indices[offset:offset + len(targets), 0]
            np.add.at(recording_correct, recording_indices, (predicted == targets).numpy())
            offset += len(targets)

    actual = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)
    correct = confusion.diagonal()
    f1_denominator = actual + predicted
    f1 = np.divide(2 * correct, f1_denominator, out=np.zeros(len(LABEL_IDS)), where=f1_denominator > 0)
    training_counts = training.class_counts
    majority = max(training_counts, key=training_counts.get)
    result = {
        "best_epoch": checkpoint["epoch"],
        "epochs": len(checkpoint["history"]["val_loss"]),
        "training_windows": len(training),
        "validation_windows": len(validation),
        "validation_correct": int(correct.sum()),
        "validation_accuracy": float(correct.sum() / len(validation)),
        "validation_loss": loss_sum / len(validation),
        "validation_macro_f1": float(f1.mean()),
        "validation_recordings": [
            {"name": record.path.name, "correct": int(hits), "windows": int(windows)}
            for record, hits, windows in zip(validation.recordings, recording_correct, recording_total)
        ],
        "majority_baseline_class": LABEL_IDS[majority],
        "majority_baseline_accuracy": float(actual[majority] / len(validation)),
        "classes": [
            {"class_id": label, "training_windows": training_counts.get(index, 0),
             "validation_windows": int(actual[index]), "validation_correct": int(correct[index]),
             "f1": float(f1[index])}
            for index, label in enumerate(LABEL_IDS)
        ],
        "confusion": confusion.tolist(),
        "history": checkpoint["history"],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    plot_history(checkpoint["history"], checkpoint["epoch"], output_dir / "learning_curves.png")
    plot_confusion(confusion, output_dir / "confusion.png")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_DIR / "outputs/notebook/stsanet.pt")
    parser.add_argument("--data", type=Path, default=PROJECT_DIR / "RB_students_CV_2026/label_yolo_csv")
    parser.add_argument("--out", type=Path, default=PROJECT_DIR / "outputs/evaluation")
    args = parser.parse_args()
    metrics = evaluate(args.checkpoint, args.data, args.out)
    print(
        f"Epoka {metrics['best_epoch']}: {metrics['validation_correct']}/{metrics['validation_windows']}, "
        f"accuracy={metrics['validation_accuracy']:.2%}, "
        f"macro F1={metrics['validation_macro_f1']:.4f}, "
        f"loss={metrics['validation_loss']:.4f}"
    )


if __name__ == "__main__":
    main()
