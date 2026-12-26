"""Wczytywanie danych YOLO Pose z archiwum do okien czasowych."""

import csv
import io
import zipfile
from pathlib import PurePosixPath

import numpy as np
import torch
from torch.utils.data import TensorDataset


JOINTS = (
    "NOSE", "LEFT_EYE", "RIGHT_EYE", "LEFT_EAR", "RIGHT_EAR",
    "LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_ELBOW", "RIGHT_ELBOW",
    "LEFT_WRIST", "RIGHT_WRIST", "LEFT_HIP", "RIGHT_HIP", "LEFT_KNEE",
    "RIGHT_KNEE", "LEFT_ANKLE", "RIGHT_ANKLE",
)
JOINT_INDEX = {name: index for index, name in enumerate(JOINTS)}
# Kolejność punktów COCO, indeksy liczone od zera.
EDGES = (
    (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6),
    (5, 6), (5, 7), (6, 8), (7, 9), (8, 10), (5, 11), (6, 12),
    (11, 12), (11, 13), (12, 14), (13, 15), (14, 16),
)
CLASSES = tuple(range(1, 17))
FEATURES = ("x", "y", "dx", "dy", "root_x", "root_y", "valid")


def read_recording(archive, name):
    with io.TextIOWrapper(archive.open(f"label/{name}"), encoding="utf-8-sig", newline="") as source:
        rows = np.array([tuple(map(int, row)) for row in csv.reader(source)], dtype=np.int64)
    frames, _, labels = rows.T
    if frames[0] < 1 or np.any(np.diff(frames) <= 0) or not np.isin(labels, (-1, *CLASSES)).all():
        raise ValueError(f"Nieprawidłowe numery klatek lub etykiety: {name}")

    frame_index = {frame: index for index, frame in enumerate(frames.tolist())}
    xy = np.zeros((len(frames), len(JOINTS), 2), dtype=np.float32)
    seen = np.zeros(xy.shape[:2], dtype=bool)
    with io.TextIOWrapper(archive.open(f"yolo_pose_csv/{name}"), encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source)
        if next(reader) != ["frame_number", "landmark", "x", "y", "z"]:
            raise ValueError(f"Nieoczekiwany nagłówek YOLO Pose: {name}")
        for frame, joint, x, y, _ in reader:
            frame = int(frame)
            if frame not in frame_index:
                continue
            row, col = frame_index[frame], JOINT_INDEX[joint]
            if seen[row, col]:
                raise ValueError(f"Powtórzony punkt {joint} w klatce {frame}: {name}")
            xy[row, col] = (float(x), float(y))
            seen[row, col] = True

    valid = seen & np.isfinite(xy).all(axis=2) & (xy != 0).any(axis=2)
    return frames, xy, valid, labels


def window_features(xy, valid):
    """Pozycje od bioder, różnice między klatkami, ruch środka i maska punktów."""
    hips = xy[:, [11, 12]].mean(axis=1)
    shoulders = xy[:, [5, 6]].mean(axis=1)
    scale = np.median(np.linalg.norm(shoulders - hips, axis=1))
    if scale < 1e-4:
        return None

    relative = (xy - hips[:, None]) / scale
    relative[~valid] = 0
    velocity = np.diff(relative, axis=0, prepend=relative[:1])
    velocity[1:][~(valid[1:] & valid[:-1])] = 0
    root = np.broadcast_to(((hips - hips[0]) / scale)[:, None], relative.shape)
    return np.concatenate((relative, velocity, root, valid[..., None]), axis=2)


def make_windows(frames, xy, valid, labels, window, stride):
    torso = valid[:, [5, 6, 11, 12]].all(axis=1)
    for start in range(0, len(frames) - window + 1, stride):
        stop = start + window
        label = labels[start]
        if (
            label < 1
            or frames[stop - 1] - frames[start] != window - 1
            or not np.all(labels[start:stop] == label)
            or not torso[start:stop].all()
        ):
            continue
        features = window_features(xy[start:stop], valid[start:stop])
        if features is not None:
            yield features, int(label) - 1, int(frames[start])


def load_windows(data, window, stride, seed, split_names=None):
    """Podział po prefiksie z nazwy nagrania (dwa pliki 017 pozostają razem)."""
    with zipfile.ZipFile(data) as archive:
        poses = {PurePosixPath(path).name for path in archive.namelist()
                 if path.startswith("yolo_pose_csv/") and path.endswith(".csv")}
        labels = {PurePosixPath(path).name for path in archive.namelist()
                  if path.startswith("label/") and path.endswith(".csv")}
        if poses != labels or not poses:
            raise ValueError("Archiwum musi mieć pary plików w label/ i yolo_pose_csv/.")
        if split_names is None:
            groups = sorted({name.split("_", 1)[0] for name in poses})
            if len(groups) < 3:
                raise ValueError("Potrzebne są co najmniej trzy grupy nagrań.")
            groups = np.random.default_rng(seed).permutation(groups).tolist()
            held_out = max(1, round(0.2 * len(groups)))
            split_groups = {"test": groups[:held_out], "validation": groups[held_out:2 * held_out],
                            "train": groups[2 * held_out:]}
            split_names = {split: [name for name in sorted(poses) if name.split("_", 1)[0] in ids]
                           for split, ids in split_groups.items()}

        dataset = {}
        summary = {}
        for split, names in split_names.items():
            samples, targets, metadata = [], [], []
            for name in names:
                recording = read_recording(archive, name)
                for features, label, frame in make_windows(*recording, window, stride):
                    samples.append(features)
                    targets.append(label)
                    metadata.append((name, frame))
            count = np.bincount(targets, minlength=len(CLASSES))
            if np.any(count == 0):
                raise ValueError(f"Podział {split} nie ma wszystkich klas. Liczności: {count.tolist()}")
            dataset[split] = (TensorDataset(torch.from_numpy(np.stack(samples)), torch.tensor(targets)), metadata)
            summary[split] = {"recordings": names, "windows": len(samples), "class_counts": count.tolist()}
    return dataset, summary
