from pathlib import Path

import cv2
import numpy as np
import pandas as pd

DATA_DIR = Path("data")
KPT_DIR = Path("output/keypoints")
VID_DIR = Path("output/videos")

FACE = [0, 1, 2, 3, 4]                          # nos, oczy, uszy
KPT_CONF = 0.5                                  # keypoint uznajemy za pewny, gdy pewność >= 0.5
MIN_R = 10                                      # najmniejszy promień koła (px)


def face_circle(kpts, W):
    """Koło (cx, cy, r) zakrywające głowę albo None, gdy nie ma pewnego punktu twarzy."""
    face = kpts[FACE][kpts[FACE, 2] >= KPT_CONF, :2].copy()
    if len(face) == 0:
        return None
    if np.ptp(face[:, 0]) > W / 2:              # twarz na szwie panoramy: punkty z lewej przesuwamy o W
        face[face[:, 0] < W / 2, 0] += W
    cx, cy = face.mean(axis=0)
    r = max(MIN_R, 1.5 * np.hypot(*(face - [cx, cy]).T).max())
    if min(kpts[5, 2], kpts[6, 2]) >= KPT_CONF:   # szerokość barków jako skala głowy
        dx = abs(kpts[5, 0] - kpts[6, 0])
        dx = min(dx, W - dx)                    # barki po dwóch stronach szwu panoramy
        r = max(r, 0.5 * np.hypot(dx, kpts[5, 1] - kpts[6, 1]))
    return cx, cy, r


def blur_circle(frame, cx, cy, r):
    """Rozmywa koło o środku (cx, cy) i promieniu r. Części poza klatką są pomijane."""
    H, W = frame.shape[:2]
    x1, x2 = max(0, int(cx - r)), min(W, int(cx + r) + 1)
    y1, y2 = max(0, int(cy - r)), min(H, int(cy + r) + 1)
    if x1 >= x2 or y1 >= y2:
        return
    roi = frame[y1:y2, x1:x2]
    k = 2 * int(r) + 1                          # rozmiar jądra rośnie z wielkością głowy
    blurred = cv2.GaussianBlur(roi, (k, k), 0)
    mask = np.zeros(roi.shape[:2], np.uint8)
    cv2.circle(mask, (int(cx) - x1, int(cy) - y1), int(r), 255, -1)
    roi[mask > 0] = blurred[mask > 0]


def anonymize(name, wrap):
    """Rozmywa twarze w całym wideo na podstawie keypointów z CSV. wrap=True tylko dla panoramy."""
    df = pd.read_csv(KPT_DIR / f"{name}.csv")
    kpt_cols = [c for c in df.columns if c not in ("frame", "person")]
    by_frame = {f: g[kpt_cols].to_numpy().reshape(-1, 17, 3) for f, g in df.groupby("frame")}

    cap = cv2.VideoCapture(str(DATA_DIR / f"{name}.avi"))
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(VID_DIR / f"{name}_anon.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    blurred, no_face = 0, 0
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        for kpts in by_frame.get(frame_idx, []):
            circle = face_circle(kpts, W)
            if circle is None:
                no_face += 1
                continue
            cx, cy, r = circle
            shifts = (-W, 0, W) if wrap else (0,)
            for s in shifts:                    # w panoramie koło może wychodzić za szew
                blur_circle(frame, cx + s, cy, r)
            blurred += 1
        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()
    total = blurred + no_face
    print(f"{name}: osoby w klatkach {total}, twarz rozmyta {blurred} ({100 * blurred / total:.1f}%), "
          f"brak pewnych punktów twarzy {no_face} ({100 * no_face / total:.1f}%)")


anonymize("cam0_short", wrap=False)
anonymize("panorama_short", wrap=True)
anonymize("cam1_short", wrap=False)
