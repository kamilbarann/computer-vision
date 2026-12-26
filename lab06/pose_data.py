"""Load fixed-length, fully annotated skeleton windows from the supplied CSVs."""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


JOINT_NAMES = (
    "NOSE", "LEFT_EYE", "RIGHT_EYE", "LEFT_EAR", "RIGHT_EAR",
    "LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_ELBOW", "RIGHT_ELBOW",
    "LEFT_WRIST", "RIGHT_WRIST", "LEFT_HIP", "RIGHT_HIP",
    "LEFT_KNEE", "RIGHT_KNEE", "LEFT_ANKLE", "RIGHT_ANKLE",
)
_JOINT_INDEX = {name: index for index, name in enumerate(JOINT_NAMES)}
_POSE_COLUMNS = ["frame_number", "landmark", "x", "y", "z"]
_FLOAT32_MAX = np.finfo(np.float32).max


@dataclass
class Recording:
    """One coordinate array per recording; overlapping windows are only indices."""

    path: Path
    frame_ids: np.ndarray
    coordinates: np.ndarray
    labels: np.ndarray
    complete_frames: np.ndarray


def _read_recording(pose_path: Path, label_path: Path) -> Recording:
    labels_by_frame: dict[int, int] = {}
    with label_path.open(newline="", encoding="utf-8-sig") as source:
        for line, row in enumerate(csv.reader(source), start=1):
            if len(row) != 3:
                raise ValueError(f"{label_path}:{line}: expected 3 columns without a header")
            try:
                frame, _, label = map(int, row)
            except ValueError as error:
                raise ValueError(f"{label_path}:{line}: expected integer labels") from error
            if frame < 1 or frame in labels_by_frame:
                raise ValueError(f"{label_path}:{line}: invalid or duplicate frame {frame}")
            if label != -1 and not 1 <= label <= 16:
                raise ValueError(f"{label_path}:{line}: class must be -1 or 1..16, got {label}")
            labels_by_frame[frame] = label - 1 if label != -1 else -1
    if not labels_by_frame:
        raise ValueError(f"{label_path}: no labels")

    frame_ids = np.array(sorted(labels_by_frame), dtype=np.int64)
    labels = np.array([labels_by_frame[int(frame)] for frame in frame_ids], dtype=np.int64)
    row_by_frame = {int(frame): index for index, frame in enumerate(frame_ids)}
    coordinates = np.zeros((len(frame_ids), len(JOINT_NAMES), 3), dtype=np.float32)
    present = np.zeros((len(frame_ids), len(JOINT_NAMES)), dtype=bool)

    with pose_path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.reader(source)
        if next(reader, None) != _POSE_COLUMNS:
            raise ValueError(f"{pose_path}: expected header {','.join(_POSE_COLUMNS)}")
        for line, row in enumerate(reader, start=2):
            if len(row) != 5:
                raise ValueError(f"{pose_path}:{line}: expected 5 columns")
            try:
                frame = int(row[0])
                xyz = tuple(map(float, row[2:]))
            except ValueError as error:
                raise ValueError(f"{pose_path}:{line}: invalid frame or coordinates") from error
            if frame not in row_by_frame:
                raise ValueError(f"{pose_path}:{line}: frame {frame} has no label row")
            if row[1] not in _JOINT_INDEX:
                raise ValueError(f"{pose_path}:{line}: unknown joint {row[1]!r}")
            if any(not math.isfinite(value) or abs(value) > _FLOAT32_MAX for value in xyz):
                raise ValueError(f"{pose_path}:{line}: coordinates must be finite float32 values")
            frame_index, joint_index = row_by_frame[frame], _JOINT_INDEX[row[1]]
            if present[frame_index, joint_index]:
                raise ValueError(f"{pose_path}:{line}: duplicate joint {row[1]} in frame {frame}")
            coordinates[frame_index, joint_index] = xyz
            present[frame_index, joint_index] = True

    return Recording(pose_path, frame_ids, coordinates, labels, present.all(axis=1))


class PoseWindowDataset(Dataset):
    """Return (T, 17, 3) float32 tensors and class IDs in 0..15.

    Only windows with consecutive frames, all 17 joints and one nonnegative
    label are included. Missing coordinates are never supplied to the model.
    Zero coordinates explicitly present in a CSV are retained as provided.
    """

    def __init__(self, recordings: list[Recording], window: int, stride: int):
        self.recordings = recordings
        self.window = window
        self.stride = stride
        indices = []
        for recording_index, recording in enumerate(recordings):
            for start in range(0, len(recording.labels) - window + 1, stride):
                stop = start + window
                label = recording.labels[start]
                if (
                    label >= 0
                    and recording.frame_ids[stop - 1] - recording.frame_ids[start] == window - 1
                    and recording.complete_frames[start:stop].all()
                    and (recording.labels[start:stop] == label).all()
                ):
                    indices.append((recording_index, start))
        self.indices = np.asarray(indices, dtype=np.int64).reshape(-1, 2)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        recording_index, start = self.indices[index]
        recording = self.recordings[recording_index]
        sample = recording.coordinates[start:start + self.window]
        return torch.from_numpy(sample), torch.tensor(recording.labels[start], dtype=torch.long)

    @property
    def class_counts(self) -> dict[int, int]:
        counts: dict[int, int] = {}
        for recording_index, start in self.indices:
            label = int(self.recordings[recording_index].labels[start])
            counts[label] = counts.get(label, 0) + 1
        return dict(sorted(counts.items()))


def build_datasets(
    data_dir: Path,
    window: int = 32,
    stride: int = 16,
    seed: int = 42,
    max_files: int | None = None,
) -> tuple[PoseWindowDataset, PoseWindowDataset]:
    """Split whole recordings into train/validation sets (approximately 80/20).

    ``data_dir`` must contain ``yolo_pose_csv`` and ``label``. ``max_files``
    selects the first sorted pairs, solely to make smoke checks inexpensive.
    """
    if window < 1 or stride < 1:
        raise ValueError("window and stride must be positive")
    if max_files is not None and max_files < 2:
        raise ValueError("max_files must be at least 2 for a recording-level split")
    data_dir = Path(data_dir)
    pose_paths = sorted((data_dir / "yolo_pose_csv").glob("*.csv"))
    label_paths = sorted((data_dir / "label").glob("*.csv"))
    pose_names = {path.name for path in pose_paths}
    label_names = {path.name for path in label_paths}
    if pose_names != label_names:
        raise ValueError(
            f"Unpaired CSVs: missing labels={sorted(pose_names - label_names)}, "
            f"missing poses={sorted(label_names - pose_names)}"
        )
    if max_files is not None:
        pose_paths = pose_paths[:max_files]
    if len(pose_paths) < 2:
        raise ValueError(f"{data_dir}: need at least 2 paired CSV recordings")

    permutation = np.random.default_rng(seed).permutation(len(pose_paths))
    validation_count = min(len(pose_paths) - 1, max(1, round(len(pose_paths) * 0.2)))
    validation_ids = set(permutation[:validation_count].tolist())
    train_recordings, validation_recordings = [], []
    for index, pose_path in enumerate(pose_paths):
        recording = _read_recording(pose_path, data_dir / "label" / pose_path.name)
        target = validation_recordings if index in validation_ids else train_recordings
        target.append(recording)

    train = PoseWindowDataset(train_recordings, window, stride)
    validation = PoseWindowDataset(validation_recordings, window, stride)
    for name, dataset in (("train", train), ("validation", validation)):
        if not len(dataset):
            raise ValueError(
                f"No complete, uniformly annotated {window}-frame windows in {name} split; "
                "check data or reduce window/stride"
            )
    return train, validation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "data_dir", nargs="?", type=Path,
        default=Path(__file__).parent / "RB_students_CV_2026" / "label_yolo_csv",
    )
    parser.add_argument("--window", type=int, default=32)
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--max-files", type=int)
    args = parser.parse_args()
    datasets = build_datasets(args.data_dir, args.window, args.stride, max_files=args.max_files)
    for name, dataset in zip(("train", "validation"), datasets):
        sample, label = dataset[0]
        missing = sum(int((~recording.complete_frames).sum()) for recording in dataset.recordings)
        print(
            f"{name}: {len(dataset.recordings)} recordings, {len(dataset)} windows, "
            f"{missing} incomplete frames excluded; sample={tuple(sample.shape)}, "
            f"dtype={sample.dtype}, label={label.item()}"
        )
        print(f"  Window counts by class (0..15): {dataset.class_counts}")


if __name__ == "__main__":
    main()
