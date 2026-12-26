"""Maski z archiwów UPEL i okna czasowe o stałej długości."""

import csv
import io
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from mask_dataloader import BinaryMaskWindowDataset


MASK_ARCHIVES = ("mask_025.zip", "mask_025_.zip")
CLASS_COUNT = 17
FRAME_SIZE = (40, 32)  # wysokość, szerokość
WINDOW_SIZE = 41
WINDOW_STEP = 5
FRAME_STEP = 4


@dataclass
class Recording:
    name: str
    person: str
    numbers: np.ndarray
    masks: np.ndarray
    labels: np.ndarray


def load_recordings(data_dir: Path) -> list[Recording]:
    with ZipFile(data_dir / "label.zip") as archive:
        csv_by_name = {
            PurePosixPath(name).stem: name
            for name in archive.namelist()
            if name.endswith(".csv")
        }
        recordings = []
        seen = set()
        for mask_archive in MASK_ARCHIVES:
            with ZipFile(data_dir / mask_archive) as masks:
                members = defaultdict(list)
                for name in masks.namelist():
                    if name.endswith("_mask.png"):
                        path = PurePosixPath(name)
                        number = BinaryMaskWindowDataset._extract_frame_num(path.name)
                        members[path.parent.name].append((number, name))
                for clip, frames in sorted(members.items()):
                    if clip in seen:
                        raise ValueError(f"Nagranie występuje w obu archiwach: {clip}")
                    seen.add(clip)
                    csv_data = archive.read(csv_by_name[clip]).decode("utf-8-sig")
                    labels_by_number = {
                        int(row[0]): max(0, int(row[2]))
                        for row in csv.reader(io.StringIO(csv_data))
                        if len(row) >= 3 and row[0].strip().isdigit()
                    }
                    if not all(label < CLASS_COUNT for label in labels_by_number.values()):
                        raise ValueError(f"Etykieta spoza zakresu 0–16: {clip}")
                    matched = sorted(pair for pair in frames if pair[0] in labels_by_number)
                    if not matched:
                        raise ValueError(f"Brak dopasowanych masek i etykiet: {clip}")
                    numbers = np.array([number for number, _ in matched], dtype=np.int32)
                    if np.any(np.diff(numbers) <= 0):
                        raise ValueError(f"Powtórzony numer klatki: {clip}")
                    labels = np.array([labels_by_number[number] for number in numbers], dtype=np.uint8)
                    height, width = FRAME_SIZE
                    images = np.empty((len(matched), height, width), dtype=np.uint8)
                    for i, (_, name) in enumerate(matched):
                        with Image.open(io.BytesIO(masks.read(name))) as image:
                            image = image.convert("L").resize((width, height), Image.Resampling.NEAREST)
                            images[i] = np.asarray(image) > 127
                    person = BinaryMaskWindowDataset.extract_person_id(clip)
                    recordings.append(Recording(clip, person, numbers, images, labels))
                    print(f"{clip}: {len(matched)} klatek, brak masek dla {len(labels_by_number) - len(matched)} etykiet", flush=True)
        missing = sorted(csv_by_name.keys() - seen)
        if missing:
            raise ValueError(f"Brak masek dla nagrań: {missing}")
    return recordings


def person_split(recordings: list[Recording], seed: int) -> dict[str, list[str]]:
    people = sorted({recording.person for recording in recordings})
    if len(people) < 8:
        raise ValueError("Podział na trening, walidację i test wymaga co najmniej 8 osób.")
    shuffled = np.random.default_rng(seed).permutation(people).tolist()
    test_count = max(1, round(0.20 * len(people)))
    val_count = max(1, round(0.15 * len(people)))
    train_start = test_count + val_count
    return {
        "train": sorted(shuffled[train_start:]),
        "validation": sorted(shuffled[test_count:train_start]),
        "test": sorted(shuffled[:test_count]),
    }


class MaskWindows(Dataset):
    def __init__(self, recordings: list[Recording], people: list[str]):
        self.recordings = [recording for recording in recordings if recording.person in people]
        self.samples = []
        for index, recording in enumerate(self.recordings):
            for start in range(0, len(recording.numbers) - WINDOW_SIZE + 1, WINDOW_STEP):
                stop = start + WINDOW_SIZE
                if recording.numbers[stop - 1] - recording.numbers[start] != WINDOW_SIZE - 1:
                    continue
                label = Counter(recording.labels[start:stop].tolist()).most_common(1)[0][0]
                self.samples.append((index, start, label))
        self.labels = np.array([label for _, _, label in self.samples], dtype=np.int64)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        recording, start, label = self.samples[index]
        frames = self.recordings[recording].masks[start : start + WINDOW_SIZE : FRAME_STEP]
        return torch.from_numpy(frames), label

    def sample_info(self, index: int) -> tuple[str, int, int]:
        recording, start, _ = self.samples[index]
        video = self.recordings[recording]
        return video.name, int(video.numbers[start]), int(video.numbers[start + WINDOW_SIZE // 2])

    def has_mixed_labels(self, index: int) -> bool:
        recording, start, _ = self.samples[index]
        labels = self.recordings[recording].labels[start : start + WINDOW_SIZE]
        return bool(np.any(labels != labels[0]))
