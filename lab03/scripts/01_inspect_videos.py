from pathlib import Path

import cv2

DATA_DIR = Path("data")
OUT_DIR = Path("output/frames")
OUT_DIR.mkdir(parents=True, exist_ok=True)

for video_path in sorted(DATA_DIR.glob("*.avi")):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Nie mogę otworzyć {video_path.name}")
        continue

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = n_frames / fps if fps > 0 else 0

    print(f"{video_path.name}: {width}x{height}, {fps:.2f} FPS, "
          f"{n_frames} klatek, {duration:.1f} s")

    # Skok do środkowej klatki i zapis podglądu
    cap.set(cv2.CAP_PROP_POS_FRAMES, n_frames // 2)
    ok, frame = cap.read()
    if ok:
        print(f"  frame.shape={frame.shape}, dtype={frame.dtype}")
        cv2.imwrite(str(OUT_DIR / f"{video_path.stem}_mid.png"), frame)

    cap.release()