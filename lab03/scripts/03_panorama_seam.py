from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

OUT_DIR = Path("output/techniques")
OUT_DIR.mkdir(parents=True, exist_ok=True)

model = YOLO("models/yolo26m-pose.pt")

frame = cv2.imread("output/frames/panorama_short_mid.png")
H, W = frame.shape[:2]
PAD = W // 8                                   # 507 px, czyli 45° sceny
IMGSZ = 1280                                   # dłuższy bok obrazu na wejściu sieci

# 1. Doklejamy z prawej początek panoramy
padded = np.hstack([frame, frame[:, :PAD]])

# 2. Detekcja na poszerzonym obrazie
result = model.predict(padded, device="mps", imgsz=IMGSZ, verbose=True)[0]

# 3. Każdą osobę liczymy raz: środek ramki musi leżeć w oknie [PAD/2, W + PAD/2)
xyxy = result.boxes.xyxy
cx = (xyxy[:, 0] + xyxy[:, 2]) / 2
keep = (cx >= PAD / 2) & (cx < W + PAD / 2)
kept = result[keep]

print(f"Okno: od {PAD / 2:.0f} do {W + PAD / 2:.0f} px")
for i in range(len(result.boxes)):
    status = "zostaje" if keep[i] else "duplikat, odrzucona"
    n_sure = int((result.keypoints.conf[i] >= 0.5).sum())
    print(f"  środek x = {cx[i].item():4.0f}, detekcja {result.boxes.conf[i].item():.2f}, "
          f"pewne keypointy {n_sure}/17 -> {status}")
print(f"Po usunięciu duplikatów zostało: {len(kept.boxes)}")

# 4. Szkielety na poszerzonym obrazie + czerwona linia tam, gdzie kończyła się panorama
vis = kept.plot()
cv2.line(vis, (W, 0), (W, H - 1), (0, 0, 255), 3)
cv2.imwrite(str(OUT_DIR / f"panorama_seam_{IMGSZ}.png"), vis)