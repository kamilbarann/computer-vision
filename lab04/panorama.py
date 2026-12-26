"""Panorama cylindryczna 185° z obrazów fisheye kamery EVK4.

Korzysta z map LUT zapisanych przez calibrate_event.py (map_pan_x.npy, map_pan_y.npy).
Dla porównania liczy też:
 - panoramę z kodem z zajęć (Y = y_cyl), która wychodzi odwrócona do góry nogami,
 - panoramę z parametrami nominalnymi (f = 370.37 px, środek matrycy, D = 0),
 - klasyczne prostowanie do obrazu perspektywicznego (cv2.fisheye.initUndistortRectifyMap).
Na koniec przetwarza całe nagranie output_sequence.mp4 (jeśli jest w folderze).
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from panorama_lut import (
    DEFAULT_HALF_HEIGHT,
    PANORAMA_HEIGHT as PAN_H,
    PANORAMA_WIDTH as PAN_W,
    cylindrical_lut,
    inside_sensor,
)

parser = argparse.ArgumentParser(description="Przetworzenie obrazów fisheye na panoramę cylindryczną.")
parser.add_argument("--video", type=Path, help="Ścieżka do opcjonalnego nagrania z zajęć")
args = parser.parse_args()
video = args.video if args.video is not None else Path("output_sequence.mp4")
if args.video is not None and not video.is_file():
    parser.error(f"brak nagrania {video}")

OUT_DIR = Path("output/panorama")
OUT_DIR.mkdir(parents=True, exist_ok=True)

K = np.load("K_calibrated.npy").astype(np.float64)
D = np.load("D_calibrated.npy").astype(np.float64)
map_x = np.load("map_pan_x.npy")
map_y = np.load("map_pan_y.npy")
with open("output/calibration.json", encoding="utf-8") as source:
    half_height = json.load(source).get("panorama_half_height", DEFAULT_HALF_HEIGHT)

EXAMPLES = {
    "frame_00097": "imgs/frame_00097.png",                    # plansza z prawej strony kadru
    "frame_00155": "imgs/frame_00155.png",                    # plansza z lewej strony
    "monitor": "data/calib_evk4_d435/04/im_00027.png",        # szachownica na monitorze
}


def remap(img, mx, my):
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def label(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (len(text) * 13 + 16, 34), (0, 0, 0), -1)
    cv2.putText(out, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return out


# 1. Kontrola mapy: które piksele panoramy leżą poza matrycą 1280x720 (czarne rogi)
image_size = (1280, 720)
inside = inside_sensor(map_x, map_y, image_size)
inside_default = inside_sensor(*cylindrical_lut(K, D), image_size)
print(f"Panorama {PAN_W}x{PAN_H}: {100 * (1 - inside.mean()):.2f}% pikseli poza matrycą "
      f"(przy wysokości z instrukcji: {100 * (1 - inside_default.mean()):.2f}%)")
mx_old, my_old = cylindrical_lut(K, D, inverted=True)
print(f"Wersja z zajęć: górny środek panoramy pobiera piksel y = {my_old[0, PAN_W // 2]:.0f}, "
      f"po poprawce y = {map_y[0, PAN_W // 2]:.0f} (góra obrazu)")

# Parametry nominalne: o ile pikseli przesuwają się pobierane punkty względem kalibracji
f_nom = 1.8 / 0.00486
K_nom = np.array([[f_nom, 0, 640.0], [0, f_nom, 360.0], [0, 0, 1]])
mx_nom, my_nom = cylindrical_lut(K_nom, np.zeros(4), half_height)
shift = np.hypot(mx_nom - map_x, my_nom - map_y)[inside]
print(f"Parametry nominalne zamiast kalibracji: przesunięcie pobieranych pikseli "
      f"średnio {shift.mean():.1f} px, maks. {shift.max():.1f} px")

# 2. Prostowanie perspektywiczne dla porównania (poziome pole widzenia 150°)
f_persp = (PAN_W / 2) / np.tan(np.radians(150 / 2))
K_persp = np.array([[f_persp, 0, PAN_W / 2], [0, f_persp, PAN_H / 2], [0, 0, 1]])
px, py = cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), K_persp, (PAN_W, PAN_H), cv2.CV_32FC1)

# 3. Przykładowe obrazy
for name, path in EXAMPLES.items():
    if not Path(path).exists():
        print(f"[pomijam] brak {path}")
        continue
    img = cv2.imread(path)
    pan = remap(img, map_x, map_y)
    cv2.imwrite(str(OUT_DIR / f"{name}_panorama.png"), pan)
    persp = remap(img, px, py)
    old = remap(img, mx_old, my_old)
    cv2.imwrite(str(OUT_DIR / f"{name}_perspective.png"), persp)
    cv2.imwrite(str(OUT_DIR / f"{name}_panorama_lab_code.png"), old)
    small = lambda a: cv2.resize(a, (640, 360), interpolation=cv2.INTER_AREA)
    grid = np.vstack([np.hstack([small(label(img, "fisheye (input)")),
                                 small(label(pan, "cylindrical panorama 185 deg"))]),
                      np.hstack([small(label(persp, "perspective, 150 deg")),
                                 small(label(old, "panorama, code from class (Y = y_cyl)"))])])
    cv2.imwrite(str(OUT_DIR / f"{name}_comparison.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"{name}: zapisano panoramę i porównanie")

# 4. Całe nagranie: obok siebie obraz z kamery i panorama
if video.is_file():
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or fps <= 0:
        parser.error(f"nie można odczytać nagrania {video}")
    video_out = OUT_DIR / "panorama_sequence.mp4"
    writer = cv2.VideoWriter(str(video_out), cv2.VideoWriter_fourcc(*"avc1"), fps, (1280, 360))
    if not writer.isOpened():
        writer.open(str(video_out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 360))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Nie można zapisać filmu do {video_out}")
    n = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[:2] != (720, 1280):
                raise ValueError(f"Klatka {n} nie ma oczekiwanego rozmiaru 1280x720")
            pan = remap(frame, map_x, map_y)
            writer.write(np.hstack([cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA),
                                    cv2.resize(pan, (640, 360), interpolation=cv2.INTER_AREA)]))
            n += 1
    finally:
        cap.release()
        writer.release()
    if n == 0:
        raise RuntimeError(f"Nagranie {video} nie zawiera klatek")
    print(f"Nagranie: {n} klatek -> {video_out}")
