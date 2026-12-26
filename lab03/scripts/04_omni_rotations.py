import math
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

OUT_DIR = Path("output/techniques")
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_ROT = 8                                      # liczba obrotów
STEP = 360 / N_ROT                             # co 45°

frame = cv2.imread("output/frames/cam1_short_mid.png")

# 1. Okrąg obrazu: jasne piksele to wnętrze, ciemne to czarna ramka
gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
_, mask = cv2.threshold(gray, 80, 255, cv2.THRESH_BINARY)
contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
largest = max(contours, key=cv2.contourArea)
(cx, cy), r = cv2.minEnclosingCircle(largest)
CX, CY = round(cx), round(cy)
R = round(r) + 10                              # 10 px zapasu, żeby nie uciąć stóp
print(f"Okrąg: środek ({CX}, {CY}), promień {round(r)}, wycinek {2 * R}x{2 * R}")

# 2. Kwadratowy wycinek z okręgiem w środku
crop = frame[CY - R:CY + R, CX - R:CX + R]

# 3. Obroty wokół środka wycinka
rotated = []
for k in range(N_ROT):
    M = cv2.getRotationMatrix2D((R, R), k * STEP, 1.0)
    rotated.append(cv2.warpAffine(crop, M, (2 * R, 2 * R)))

# 4. Detekcja na wszystkich obrotach naraz (jeden batch)
model = YOLO("models/yolo26m-pose.pt")
results = model.predict(rotated, device="mps", verbose=False)

# 5. Wypisanie detekcji i siatka podglądów
tiles = []
for k, res in enumerate(results):
    print(f"\nObrót {k * STEP:5.1f}°: detekcje {len(res.boxes)}")
    for i in range(len(res.boxes)):
        x1, y1, x2, y2 = res.boxes.xyxy[i].tolist()
        bx, by = (x1 + x2) / 2, (y1 + y2) / 2
        tilt = math.degrees(math.atan2(bx - R, by - R))    # 0° = prosto w dół od środka
        n_sure = int((res.keypoints.conf[i] >= 0.5).sum())
        print(f"  przechył {tilt:6.1f}°, detekcja {res.boxes.conf[i].item():.2f}, "
              f"pewne keypointy {n_sure}/17")

    tile = res.plot()
    cv2.putText(tile, f"{k * STEP:.0f} deg", (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 255), 4)  # tylko ASCII, bez polskich znaków
    tiles.append(cv2.resize(tile, None, fx=0.5, fy=0.5))

grid = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])])
cv2.imwrite(str(OUT_DIR / "cam1_rotations.png"), grid)