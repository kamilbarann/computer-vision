from pathlib import Path

import cv2
from ultralytics import YOLO

FRAMES_DIR = Path("output/frames")
OUT_DIR = Path("output/baseline")
OUT_DIR.mkdir(parents=True, exist_ok=True)

model = YOLO("models/yolo26m-pose.pt")  # przy pierwszym uruchomieniu pobierze wagi

for img_path in sorted(FRAMES_DIR.glob("*_mid.png")):
    result = model.predict(str(img_path), device="mps", verbose=False)[0]

    n_people = len(result.boxes)
    print(
        f"\n{img_path.name}: wykryte osoby: {n_people}, "
        f"keypoints.data.shape={tuple(result.keypoints.data.shape)}"
    )

    for i in range(n_people):
        box_conf = result.boxes.conf[i].item()
        kpt_conf = result.keypoints.conf[i]  # 17 pewności tej osoby
        n_sure = int((kpt_conf >= 0.5).sum())
        print(f"  osoba {i}: detekcja {box_conf:.2f}, pewne keypointy {n_sure}/17")

    annotated = result.plot()  # kopia obrazu z ramkami i szkieletami (BGR)
    cv2.imwrite(str(OUT_DIR / img_path.name), annotated)
