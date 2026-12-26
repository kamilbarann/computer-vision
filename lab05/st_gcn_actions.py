"""Rozpoznawanie akcji na szkieletach YOLO Pose za pomocą ST-GCN."""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from pose_windows import CLASSES, EDGES, FEATURES, JOINTS, load_windows


class SpatialTemporalBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.spatial = nn.Sequential(
            nn.Conv2d(2 * in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
        )
        self.temporal = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=(5, 1), stride=(stride, 1),
                      padding=(2, 0), bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=(stride, 1))

    def forward(self, x, adjacency):
        neighbours = x @ adjacency
        spatial = self.spatial(torch.cat((x, neighbours), dim=1))
        return torch.relu(self.temporal(spatial) + self.skip(x))


class STGCN(nn.Module):
    def __init__(self):
        super().__init__()
        adjacency = torch.zeros(len(JOINTS), len(JOINTS))
        for a, b in EDGES:
            adjacency[a, b] = adjacency[b, a] = 1
        self.register_buffer("adjacency", adjacency / adjacency.sum(dim=0))
        self.blocks = nn.ModuleList([
            SpatialTemporalBlock(len(FEATURES), 24, 2),
            SpatialTemporalBlock(24, 32, 2),
            SpatialTemporalBlock(32, 48, 1),
        ])
        self.classifier = nn.Sequential(
            nn.Linear(2 * 48 * len(JOINTS), 96), nn.ReLU(), nn.Dropout(0.25),
            nn.Linear(96, len(CLASSES)),
        )

    def forward(self, x):
        x = x.permute(0, 3, 1, 2).contiguous()  # B, C, T, V
        for block in self.blocks:
            x = block(x, self.adjacency)
        pooled = torch.cat((x.mean(dim=2), x.amax(dim=2)), dim=1)
        return self.classifier(pooled.flatten(1))


def metrics(scores, truth):
    count = len(CLASSES)
    prediction = scores.argmax(axis=1)
    matrix = np.bincount(count * truth + prediction, minlength=count * count).reshape(count, count)
    hit = matrix.diagonal()
    f1 = 2 * hit / np.maximum(1, matrix.sum(axis=0) + matrix.sum(axis=1))
    recall = hit / np.maximum(1, matrix.sum(axis=1))
    return {
        "accuracy": float(hit.sum() / matrix.sum()),
        "macro_f1": float(f1.mean()),
        "balanced_accuracy": float(recall.mean()),
        "confusion": matrix.tolist(),
        "class_f1": f1.tolist(),
    }, prediction


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    predictions, labels = [], []
    for features, truth in loader:
        predictions.append(model(features.to(device)).cpu().numpy())
        labels.append(truth.numpy())
    truth = np.concatenate(labels)
    evaluation, prediction = metrics(np.concatenate(predictions), truth)
    return evaluation, truth, prediction


def make_loader(dataset, batch_size, seed, shuffle=False):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(seed))


def run(args):
    if args.window < 2 or args.stride < 1 or args.epochs < 1 or args.batch_size < 1 or args.threads < 1:
        raise ValueError("Niepoprawna długość okna, krok, liczba epok, rozmiar partii lub liczba wątków.")
    output_dir = args.output or Path("sprawdzenie" if args.checkpoint else "output")
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    output_dir.mkdir(parents=True, exist_ok=True)
    model = STGCN().to(device)

    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
        config = checkpoint["config"]
        model.load_state_dict(checkpoint["weights"])
        history = []
        best_epoch = checkpoint["epoch"]
        datasets, summary = load_windows(args.data, config["window"], config["stride"], config["seed"],
                                         {"test": checkpoint["test_recordings"]})
        majority = checkpoint["majority"]
    else:
        config = {"window": args.window, "stride": args.stride, "seed": args.seed, "epochs": args.epochs,
                  "batch_size": args.batch_size, "learning_rate": 0.001, "device": str(device)}
        datasets, summary = load_windows(args.data, args.window, args.stride, args.seed)
        for split, info in summary.items():
            print(f"{split}: {len(info['recordings'])} nagrań, {info['windows']} okien, {info['recordings']}", flush=True)
        train = make_loader(datasets["train"][0], args.batch_size, args.seed, shuffle=True)
        validation = make_loader(datasets["validation"][0], args.batch_size, args.seed)
        train_counts = torch.tensor(summary["train"]["class_counts"], dtype=torch.float32)
        majority = int(train_counts.argmax())
        class_weights = (train_counts.mean() / train_counts).sqrt().to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=0.0001)
        history = []
        best_f1 = -1
        checkpoint_path = output_dir / "st_gcn.pt"
        for epoch in range(1, args.epochs + 1):
            model.train()
            total_loss = 0.0
            for features, labels in train:
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(features.to(device)), labels.to(device))
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(labels)
            result, _, _ = evaluate(model, validation, device)
            scheduler.step()
            record = {"epoch": epoch, "train_loss": total_loss / len(train.dataset),
                      "validation_accuracy": result["accuracy"], "validation_macro_f1": result["macro_f1"]}
            history.append(record)
            print(f"Epoka {epoch:2d} | loss {record['train_loss']:.4f} | "
                  f"val acc {result['accuracy']:.4f} | val macro-F1 {result['macro_f1']:.4f}", flush=True)
            if result["macro_f1"] > best_f1:
                best_f1, best_epoch = result["macro_f1"], epoch
                torch.save({"weights": model.state_dict(), "config": config, "epoch": epoch, "majority": majority,
                            "test_recordings": summary["test"]["recordings"]}, checkpoint_path)
        model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True)["weights"])

    test = make_loader(datasets["test"][0], args.batch_size, args.seed)
    result, truth, prediction = evaluate(model, test, device)
    baseline = np.eye(len(CLASSES))[np.full(len(truth), majority)]
    baseline_result, _ = metrics(baseline, truth)
    output = {
        "config": config, "splits": summary, "best_epoch": best_epoch,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "history": history, "test": result,
        "majority_baseline": {"class": CLASSES[majority], **baseline_result},
    }
    (output_dir / "metrics.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    with (output_dir / "test_predictions.csv").open("w", encoding="utf-8", newline="") as destination:
        writer = csv.writer(destination)
        writer.writerow(("recording", "start_frame", "end_frame", "truth", "prediction"))
        for (name, start), label, predicted in zip(datasets["test"][1], truth, prediction, strict=True):
            writer.writerow((name, start, start + config["window"] - 1, CLASSES[label], CLASSES[predicted]))
    print(f"Test | accuracy {result['accuracy']:.4f} | macro-F1 {result['macro_f1']:.4f} | "
          f"balanced accuracy {result['balanced_accuracy']:.4f} | najlepsza epoka {best_epoch}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).with_name("yolo_data_csv.zip"))
    parser.add_argument("--output", type=Path, help="Katalog wyników, domyślnie output lub sprawdzenie z --checkpoint.")
    parser.add_argument("--checkpoint", type=Path, help="Odtwórz ewaluację zapisanego modelu bez treningu.")
    parser.add_argument("--window", type=int, default=48)
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=min(3, os.cpu_count() or 1))
    parser.add_argument("--device", default="cpu")
    run(parser.parse_args())
