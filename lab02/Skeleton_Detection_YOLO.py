# -*- coding: utf-8 -*-
"""
Skeleton (human pose) detection with YOLO on frames recorded by the Go2 robot's onboard camera.

The dataset has no ground-truth keypoints, so effectiveness is measured with proxy statistics:
how often a person is detected, how confident the detections are, which skeleton keypoints
are found and how fast inference runs. Example frames and all frames without any detection
are saved for visual inspection (e.g. to count missed people by hand).

Usage (from the lab02 folder):
    uv run python Skeleton_Detection_YOLO.py
    uv run python Skeleton_Detection_YOLO.py --models yolo26n-pose.pt --video
"""

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
import torch
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
FRAMES_DIR = BASE_DIR / "data" / "go2" / "imgs"
OUT_DIR = BASE_DIR / "figures" / "yolo"

# COCO keypoint order used by all Ultralytics pose models
KEYPOINT_NAMES = [
    "nose",
    "left eye",
    "right eye",
    "left ear",
    "right ear",
    "left shoulder",
    "right shoulder",
    "left elbow",
    "right elbow",
    "left wrist",
    "right wrist",
    "left hip",
    "right hip",
    "left knee",
    "right knee",
    "left ankle",
    "right ankle",
]
BODY_PARTS = {"head": range(0, 5), "arms": range(5, 11), "legs": range(11, 17)}
KEYPOINT_CONF = (
    0.5  # a keypoint counts as found when its confidence is above this value
)

# One fixed color per model, in the order given in --models
MODEL_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
TEXT_COLOR = "#0b0b0b"
NEUTRAL_COLOR = "#52514e"
GRID_COLOR = "#e1e0d9"
AXIS_COLOR = "#c3c2b7"


def style_axis(ax, title, xlabel, ylabel):
    """
    Recessive axes and grid, so the data carries the visual weight.
    """
    ax.set_title(title, color=TEXT_COLOR, fontsize=11, loc="left")
    ax.set_xlabel(xlabel, color=NEUTRAL_COLOR)
    ax.set_ylabel(ylabel, color=NEUTRAL_COLOR)
    ax.grid(True, axis="y", color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=AXIS_COLOR, labelcolor=NEUTRAL_COLOR)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS_COLOR)


def synchronize(device):
    """
    GPU work runs asynchronously: wait until it is finished before reading the clock.
    (Ultralytics' own timing synchronizes CUDA, but not Apple MPS.)
    """
    if device == "mps":
        torch.mps.synchronize()
    elif device != "cpu" and torch.cuda.is_available():
        torch.cuda.synchronize()


def run_model(weights, frames, device, conf, sample_ids, video_path=None):
    """
    Runs one YOLO pose model on all frames and collects per-frame and per-person statistics.
    """
    model = YOLO(weights)
    max_conf = np.zeros(len(frames))  # best person confidence per frame (0 = nobody)
    persons = np.zeros(len(frames), dtype=int)  # detected persons per frame
    box_conf, keypoint_conf, frame_ms = [], [], []
    samples, no_detection = {}, []
    writer = None

    for i, frame in enumerate(frames):
        # One frame per call: a list source would be loaded and run as one huge batch.
        # Time is measured end to end: reading, preprocessing, inference and postprocessing.
        start = time.perf_counter()
        result = model.predict(str(frame), device=device, conf=conf, verbose=False)[0]
        synchronize(device)
        elapsed_ms = 1000 * (time.perf_counter() - start)
        n = len(result.boxes)
        persons[i] = n
        if n:
            max_conf[i] = float(result.boxes.conf.max())
            box_conf.extend(result.boxes.conf.cpu().tolist())
            keypoint_conf.extend(result.keypoints.conf.cpu().numpy())
        else:
            no_detection.append(i)
        if i > 0:  # the first frame includes model warm-up
            frame_ms.append(elapsed_ms)

        if i in sample_ids or video_path is not None:
            annotated = result.plot()  # BGR image with boxes and skeletons
            if i in sample_ids:
                samples[i] = annotated[:, :, ::-1]
            if video_path is not None:
                if writer is None:
                    height, width = annotated.shape[:2]
                    writer = cv2.VideoWriter(
                        str(video_path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        15,
                        (width, height),
                    )
                writer.write(annotated)
    if writer is not None:
        writer.release()

    keypoint_conf = np.array(keypoint_conf).reshape(-1, len(KEYPOINT_NAMES))
    return {
        "name": Path(weights).stem,
        "max_conf": max_conf,
        "persons": persons,
        "box_conf": np.array(box_conf),
        "found": keypoint_conf > KEYPOINT_CONF,  # (detected persons, 17) boolean
        "frame_ms": np.array(frame_ms),
        "samples": samples,
        "no_detection": no_detection,
    }


def summarize(run):
    """
    One row of the summary table for a model.
    """
    found = run["found"]
    row = {
        "model": run["name"],
        "frames_with_person_%": round(100 * (run["persons"] > 0).mean(), 1),
        "persons_per_frame": round(run["persons"].mean(), 2),
        "mean_person_conf": round(run["box_conf"].mean(), 3)
        if len(run["box_conf"])
        else 0.0,
        "keypoints_found_per_person": round(found.sum(axis=1).mean(), 1)
        if len(found)
        else 0.0,
    }
    for part, ids in BODY_PARTS.items():
        row[f"{part}_found_%"] = (
            round(100 * found[:, list(ids)].mean(), 1) if len(found) else 0.0
        )
    row["time_ms_per_frame"] = round(run["frame_ms"].mean(), 1)
    row["frames_per_second"] = round(1000 / run["frame_ms"].mean(), 1)
    return row


def plot_keypoint_visibility(runs, path):
    """
    For every keypoint: share of detected persons in which the keypoint was found, per model.
    """
    x = np.arange(len(KEYPOINT_NAMES))
    width = 0.8 / len(runs)
    fig, ax = plt.subplots(figsize=(14, 5))
    for k, (run, color) in enumerate(zip(runs, MODEL_COLORS)):
        share = (
            100 * run["found"].mean(axis=0) if len(run["found"]) else np.zeros(len(x))
        )
        ax.bar(
            x + (k - (len(runs) - 1) / 2) * width,
            share,
            width * 0.9,
            color=color,
            label=run["name"],
        )
    for boundary in (4.5, 10.5):
        ax.axvline(boundary, color=AXIS_COLOR, linestyle="--", linewidth=1)
    for part, ids in BODY_PARTS.items():
        ax.text(
            np.mean(list(ids)), 104, part, ha="center", color=NEUTRAL_COLOR, fontsize=10
        )
    ax.set_xticks(x, KEYPOINT_NAMES, rotation=45, ha="right")
    ax.set_ylim(0, 110)
    style_axis(
        ax,
        f"Keypoints found (confidence > {KEYPOINT_CONF}) among detected persons",
        "",
        "% of detected persons",
    )
    ax.legend(
        frameon=False, labelcolor=NEUTRAL_COLOR, loc="upper left", bbox_to_anchor=(1, 1)
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_timeline(runs, path):
    """
    Best person confidence in every frame of the sequence (0 = no person detected), one panel per model.
    """
    fig, axes = plt.subplots(
        len(runs), 1, figsize=(14, 2.2 * len(runs)), sharex=True, squeeze=False
    )
    for ax, run, color in zip(axes[:, 0], runs, MODEL_COLORS):
        frames = np.arange(len(run["max_conf"]))
        ax.plot(frames, run["max_conf"], color=color, linewidth=1.5)
        ax.scatter(
            run["no_detection"],
            np.zeros(len(run["no_detection"])),
            color=NEUTRAL_COLOR,
            marker="|",
            s=60,
            label="no person detected",
        )
        ax.set_ylim(-0.05, 1.05)
        style_axis(ax, run["name"], "", "confidence")
        ax.legend(
            frameon=False, labelcolor=NEUTRAL_COLOR, loc="lower right", fontsize=9
        )
    axes[-1, 0].set_xlabel("Frame index", color=NEUTRAL_COLOR)
    fig.suptitle(
        "Best person detection confidence per frame", color=TEXT_COLOR, fontsize=13
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_grid(images, titles, path, title, columns=4):
    """
    Grid of images (annotated examples or frames without detections).
    """
    rows = max(1, int(np.ceil(len(images) / columns)))
    fig, axes = plt.subplots(
        rows, columns, figsize=(4 * columns, 2.6 * rows), squeeze=False
    )
    for ax in axes.flat:
        ax.axis("off")
    for ax, image, image_title in zip(axes.flat, images, titles):
        ax.imshow(image)
        ax.set_title(image_title, fontsize=9, color=NEUTRAL_COLOR)
    fig.suptitle(title, color=TEXT_COLOR, fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Test YOLO skeleton detection on the Go2 camera frames."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["yolo26n-pose.pt", "yolo26s-pose.pt", "yolo26m-pose.pt"],
        help="Ultralytics pose weights (downloaded automatically on first use)",
    )
    parser.add_argument(
        "--conf", type=float, default=0.25, help="person detection confidence threshold"
    )
    parser.add_argument(
        "--device",
        default=None,
        help="'mps', 'cpu' or a CUDA index; default: best available",
    )
    parser.add_argument(
        "--examples", type=int, default=12, help="evenly spaced example frames to save"
    )
    parser.add_argument(
        "--video", action="store_true", help="also save an annotated .mp4 per model"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if len(args.models) > len(MODEL_COLORS):
        raise SystemExit(f"At most {len(MODEL_COLORS)} models can be compared at once.")
    device = args.device or (
        "0"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    frames = sorted(FRAMES_DIR.glob("*.png"))
    if not frames:
        raise SystemExit(f"No frames found in {FRAMES_DIR}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sample_ids = set(
        np.linspace(0, len(frames) - 1, args.examples).astype(int).tolist()
    )
    print(f"{len(frames)} frames from {FRAMES_DIR}, device: {device}")

    runs = []
    for weights in args.models:
        print(f"Running {weights} ...")
        video_path = OUT_DIR / f"{Path(weights).stem}.mp4" if args.video else None
        run = run_model(weights, frames, device, args.conf, sample_ids, video_path)
        runs.append(run)

        ids = sorted(run["samples"])
        plot_grid(
            [run["samples"][i] for i in ids],
            [frames[i].stem for i in ids],
            OUT_DIR / f"examples_{run['name']}.png",
            f"{run['name']}: example frames",
        )
        missed = run["no_detection"][:40]
        plot_grid(
            [cv2.imread(str(frames[i]))[:, :, ::-1] for i in missed],
            [frames[i].stem for i in missed],
            OUT_DIR / f"no_detection_{run['name']}.png",
            f"{run['name']}: frames without a detected person "
            f"({len(run['no_detection'])} in total, first {len(missed)} shown)",
            columns=8,
        )

    rows = [summarize(run) for run in runs]
    with open(OUT_DIR / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    plot_keypoint_visibility(runs, OUT_DIR / "keypoint_visibility.png")
    plot_timeline(runs, OUT_DIR / "detections_timeline.png")

    print()
    for key in rows[0]:
        print(f"{key:<28}" + "".join(f"{str(row[key]):>18}" for row in rows))
    print(f"\nResults saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
