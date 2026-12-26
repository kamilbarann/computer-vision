"""Trening CNN na oknach masek i ewaluacja na osobach spoza treningu."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from mask_windows import (
    CLASS_COUNT,
    FRAME_SIZE,
    FRAME_STEP,
    WINDOW_SIZE,
    WINDOW_STEP,
    MaskWindows,
    load_recordings,
    person_split,
)


class MaskCNN(nn.Module):
    def __init__(self):
        super().__init__()
        frames = (WINDOW_SIZE - 1) // FRAME_STEP + 1
        self.features = nn.Sequential(
            nn.Conv2d(frames, 24, 5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(),
            nn.Conv2d(24, 40, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(40),
            nn.ReLU(),
            nn.Conv2d(40, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((3, 3)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 3 * 3, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, CLASS_COUNT),
        )

    def forward(self, clips):
        return self.classifier(self.features(clips))


def get_metrics(matrix: np.ndarray) -> dict:
    correct = np.diag(matrix)
    actual = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    precision = correct / np.maximum(predicted, 1)
    recall = correct / np.maximum(actual, 1)
    f1 = 2 * correct / np.maximum(actual + predicted, 1)
    return {
        "accuracy": float(correct.sum() / matrix.sum()),
        "balanced_accuracy": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "action_macro_f1": float(f1[1:].mean()),
        "confusion_matrix": matrix.tolist(),
        "per_class": [
            {
                "class": index,
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(actual[index]),
            }
            for index in range(CLASS_COUNT)
        ],
    }


def run_epoch(model, loader, loss_fn, device, optimizer=None, collect=False):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_weight = 0.0
    matrix = np.zeros((CLASS_COUNT, CLASS_COUNT), dtype=np.int64)
    predictions = []
    true_labels = []
    with torch.set_grad_enabled(training):
        for clips, labels in loader:
            clips = clips.to(device=device, dtype=torch.float32)
            targets = labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(clips)
            loss_sum = loss_fn(logits, targets)
            weight = len(targets) if loss_fn.weight is None else loss_fn.weight[targets].sum()
            if training:
                (loss_sum / weight).backward()
                optimizer.step()
            total_loss += float(loss_sum.detach())
            total_weight += float(weight)
            predicted = logits.detach().argmax(dim=1).cpu().numpy()
            true = labels.numpy()
            pairs = true * CLASS_COUNT + predicted
            matrix += np.bincount(pairs, minlength=CLASS_COUNT ** 2).reshape(matrix.shape)
            if collect:
                predictions.extend(predicted.tolist())
                true_labels.extend(true.tolist())
    return total_loss / total_weight, matrix, true_labels, predictions


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def evaluate(model, loader, dataset, train_majority, device, output):
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    loss, matrix, labels, predictions = run_epoch(model, loader, loss_fn, device, collect=True)
    metrics = get_metrics(matrix)
    baseline = np.zeros_like(matrix)
    baseline[:, train_majority] = matrix.sum(axis=1)
    majority = get_metrics(baseline)
    metrics["loss"] = loss
    metrics["majority_baseline"] = {
        "class": train_majority,
        "accuracy": majority["accuracy"],
        "macro_f1": majority["macro_f1"],
    }
    people = {recording.name: recording.person for recording in dataset.recordings}
    by_person = {person: [0, 0] for person in sorted(set(people.values()))}
    by_label_mix = {"uniform": [0, 0], "mixed": [0, 0]}
    with (output / "test_predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["person", "recording", "start_frame", "center_frame", "label", "prediction"])
        for index, (true, pred) in enumerate(zip(labels, predictions, strict=True)):
            name, start, center = dataset.sample_info(index)
            person = people[name]
            writer.writerow([person, name, start, center, true, pred])
            correct = int(true == pred)
            by_person[person][0] += correct
            by_person[person][1] += 1
            label_mix = "mixed" if dataset.has_mixed_labels(index) else "uniform"
            by_label_mix[label_mix][0] += correct
            by_label_mix[label_mix][1] += 1
    metrics["by_person"] = {
        person: {"accuracy": correct / count, "windows": count}
        for person, (correct, count) in by_person.items()
    }
    metrics["by_label_mix"] = {
        name: {"accuracy": correct / count, "windows": count, "correct": correct}
        for name, (correct, count) in by_label_mix.items()
        if count
    }
    save_json(output / "test_metrics.json", metrics)
    print(f"Test: accuracy={metrics['accuracy']:.4f}, macro-F1={metrics['macro_f1']:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("."), help="Katalog z trzema archiwami UPEL.")
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--checkpoint", type=Path, help="Przelicz test z zapisanymi wagami.")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1:
        parser.error("Liczba epok, rozmiar paczki i liczba wątków muszą być dodatnie.")

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = None
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)

    recordings = load_recordings(args.data_dir)
    split = checkpoint["split"] if checkpoint is not None else person_split(recordings, args.seed)
    split_people = [person for group in split.values() for person in group]
    unique_people = set(split_people)
    recorded_people = {recording.person for recording in recordings}
    if len(split_people) != len(unique_people) or unique_people != recorded_people:
        raise ValueError("Podział musi przypisać każdą dostępną osobę dokładnie raz.")
    datasets = {name: MaskWindows(recordings, people) for name, people in split.items()}
    counts = {
        name: np.bincount(dataset.labels, minlength=CLASS_COUNT)
        for name, dataset in datasets.items()
    }
    if any(len(dataset) == 0 for dataset in datasets.values()) or np.any(counts["train"] == 0):
        raise ValueError("Brak okien w którymś zbiorze lub brak klasy w zbiorze treningowym.")
    config = {
        "seed": checkpoint.get("seed") if checkpoint is not None else args.seed,
        "split": split,
        "window_size": WINDOW_SIZE,
        "window_step": WINDOW_STEP,
        "frame_step": FRAME_STEP,
        "frame_size": FRAME_SIZE,
        "class_counts": {name: values.tolist() for name, values in counts.items()},
        "recordings": {name: [r.name for r in data.recordings] for name, data in datasets.items()},
        "frames": {r.name: len(r.numbers) for r in recordings},
    }
    save_json(args.output / "split.json", config)
    for name, dataset in datasets.items():
        print(f"{name}: {len(dataset)} okien, osoby {split[name]}", flush=True)
    loaders = {
        name: DataLoader(data, batch_size=args.batch_size, shuffle=(name == "train"))
        for name, data in datasets.items()
    }
    model = MaskCNN().to(device)
    train_majority = int(counts["train"].argmax())
    if checkpoint is None:
        class_weights = torch.from_numpy(counts["train"].astype(np.float32)).rsqrt()
        class_weights /= class_weights.mean()
        train_loss = nn.CrossEntropyLoss(weight=class_weights.to(device), reduction="sum")
        val_loss = nn.CrossEntropyLoss(reduction="sum")
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=0.00005)
        history = []
        best_f1 = -1.0
        model_path = args.output / "mask_cnn.pt"
        for epoch in range(1, args.epochs + 1):
            tr_loss, tr_matrix, _, _ = run_epoch(model, loaders["train"], train_loss, device, optimizer)
            va_loss, va_matrix, _, _ = run_epoch(model, loaders["validation"], val_loss, device)
            tr_metrics = get_metrics(tr_matrix)
            va_metrics = get_metrics(va_matrix)
            entry = {
                "epoch": epoch,
                "train_loss": tr_loss,
                "train_accuracy": tr_metrics["accuracy"],
                "train_macro_f1": tr_metrics["macro_f1"],
                "validation_loss": va_loss,
                "validation_accuracy": va_metrics["accuracy"],
                "validation_macro_f1": va_metrics["macro_f1"],
            }
            history.append(entry)
            save_json(args.output / "history.json", history)
            if va_metrics["macro_f1"] > best_f1:
                best_f1 = va_metrics["macro_f1"]
                torch.save(
                    {"model": model.state_dict(), "split": split, "epoch": epoch, "seed": args.seed},
                    model_path,
                )
            scheduler.step()
            print(
                f"Epoka {epoch:2d}/{args.epochs}: train F1={tr_metrics['macro_f1']:.4f}, "
                f"val F1={va_metrics['macro_f1']:.4f}, val acc={va_metrics['accuracy']:.4f}",
                flush=True,
            )
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    print(f"Ewaluacja wag z epoki {checkpoint['epoch']}", flush=True)
    evaluate(model, loaders["test"], datasets["test"], train_majority, device, args.output)


if __name__ == "__main__":
    main()
