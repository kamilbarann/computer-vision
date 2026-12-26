import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

DATA_DIR = Path("data")
KPT_DIR = Path("output/keypoints")
VID_DIR = Path("output/videos")
KPT_DIR.mkdir(parents=True, exist_ok=True)
VID_DIR.mkdir(parents=True, exist_ok=True)

# 17 keypointów COCO w kolejności, w jakiej zwraca je YOLO
KPT_NAMES = ["nose", "left_eye", "right_eye", "left_ear", "right_ear",
             "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
             "left_wrist", "right_wrist", "left_hip", "right_hip",
             "left_knee", "right_knee", "left_ankle", "right_ankle"]

# Kości szkieletu jako pary indeksów keypointów
SKELETON = [(0, 1), (0, 2), (1, 3), (2, 4),             # twarz
            (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),    # barki i ręce
            (5, 11), (6, 12), (11, 12),                 # tułów
            (11, 13), (13, 15), (12, 14), (14, 16)]     # nogi

DRAW_CONF = 0.5                                 # rysujemy tylko pewne keypointy

# cam1: okrąg obrazu dookólnego (z 04_omni_rotations.py: środek 1019, 772, promień 450 + 10 px zapasu)
CX, CY, R = 1019, 772, 460
N_ROT = 8                                       # obroty co 45°
STEP = 360 / N_ROT
MAX_TILT = 30                                   # bierzemy tylko widoki z przechyłem do 30°
IOU_THR = 0.5                                   # powyżej tego progu dwie detekcje to ta sama osoba

model = YOLO("models/yolo26m-pose.pt")


def detect_fisheye(frame):
    """cam0: YOLO bezpośrednio na klatce. Zwraca tablicę (liczba_osób, 17, 3)."""
    result = model.predict(frame, device="mps", verbose=False)[0]
    return result.keypoints.data.cpu().numpy()


def detect_panorama(frame):
    """Panorama: doklejony pasek z lewej krawędzi, okno o szerokości W, imgsz 1280."""
    W = frame.shape[1]
    pad = W // 8
    padded = np.hstack([frame, frame[:, :pad]])
    result = model.predict(padded, device="mps", imgsz=1280, verbose=False)[0]
    xyxy = result.boxes.xyxy.cpu().numpy()
    cx = (xyxy[:, 0] + xyxy[:, 2]) / 2
    keep = (cx >= pad / 2) & (cx < W + pad / 2)
    kpts = result.keypoints.data.cpu().numpy()[keep]
    kpts[:, :, 0] %= W                          # x z doklejonego paska wraca na początek panoramy
    return kpts


def kpt_box(kpts):
    """Prostokąt [x1, y1, x2, y2] obejmujący pewne keypointy (gdy są mniej niż 2, wszystkie)."""
    sure = kpts[kpts[:, 2] >= 0.5, :2]
    pts = sure if len(sure) >= 2 else kpts[:, :2]
    return [*pts.min(axis=0), *pts.max(axis=0)]


def iou(a, b):
    """IoU dwóch prostokątów [x1, y1, x2, y2]."""
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def detect_omni(frame):
    """cam1: wycinek z okręgiem, 8 obrotów, dla każdej osoby najpewniejszy prawie pionowy widok."""
    crop = frame[CY - R:CY + R, CX - R:CX + R]
    matrices = [cv2.getRotationMatrix2D((R, R), k * STEP, 1.0) for k in range(N_ROT)]
    rotated = [cv2.warpAffine(crop, M, (2 * R, 2 * R)) for M in matrices]
    results = model.predict(rotated, device="mps", verbose=False)    # jeden batch 8 obrazów

    # 1. Kandydaci: osoby z małym przechyłem, keypointy przeliczone do współrzędnych klatki
    candidates = []
    for M, res in zip(matrices, results):
        Minv = cv2.invertAffineTransform(M)
        xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        for (x1, y1, x2, y2), conf, kpts in zip(xyxy, confs, res.keypoints.data.cpu().numpy()):
            tilt = math.degrees(math.atan2((x1 + x2) / 2 - R, (y1 + y2) / 2 - R))
            if abs(tilt) > MAX_TILT:
                continue
            xy1 = np.hstack([kpts[:, :2], np.ones((17, 1))])      # współrzędne jednorodne
            kpts[:, :2] = xy1 @ Minv.T + [CX - R, CY - R]         # obrót wstecz i przesunięcie
            candidates.append((conf, kpts))

    # 2. Ta sama osoba z sąsiednich obrotów: zostaje najpewniejsza detekcja (NMS)
    candidates.sort(key=lambda c: c[0], reverse=True)
    people = []
    for conf, kpts in candidates:
        if all(iou(kpt_box(kpts), kpt_box(p)) <= IOU_THR for p in people):
            people.append(kpts)
    return np.array(people).reshape(-1, 17, 3)


def draw(frame, people):
    """Rysuje szkielety na klatce."""
    for kpts in people:
        for a, b in SKELETON:
            if kpts[a, 2] >= DRAW_CONF and kpts[b, 2] >= DRAW_CONF:
                pa = (int(kpts[a, 0]), int(kpts[a, 1]))
                pb = (int(kpts[b, 0]), int(kpts[b, 1]))
                if abs(pa[0] - pb[0]) > frame.shape[1] / 2:   # kość przecina szew panoramy
                    continue
                cv2.line(frame, pa, pb, (0, 255, 0), 3)
        for x, y, conf in kpts:
            if conf >= DRAW_CONF:
                cv2.circle(frame, (int(x), int(y)), 6, (0, 0, 255), -1)
    return frame


def process(name, detect):
    """Całe wideo: keypointy do CSV, szkielety do wideo demonstracyjnego."""
    cap = cv2.VideoCapture(str(DATA_DIR / f"{name}.avi"))
    fps = cap.get(cv2.CAP_PROP_FPS)
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    writer = cv2.VideoWriter(str(VID_DIR / f"{name}_pose.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    rows = []
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:                              # koniec wideo
            break
        people = detect(frame)
        for person, kpts in enumerate(people):
            rows.append([frame_idx, person, *kpts.flatten()])
        writer.write(draw(frame, people))
        frame_idx += 1
        if frame_idx % 100 == 0:
            print(f"  {name}: {frame_idx} klatek")

    cap.release()
    writer.release()

    columns = ["frame", "person"] + [f"{n}_{v}" for n in KPT_NAMES for v in ("x", "y", "conf")]
    pd.DataFrame(rows, columns=columns).to_csv(KPT_DIR / f"{name}.csv", index=False,
                                               float_format="%.2f")
    print(f"{name}: {frame_idx} klatek, {len(rows)} wierszy w CSV")


process("cam0_short", detect_fisheye)
process("panorama_short", detect_panorama)
process("cam1_short", detect_omni)
