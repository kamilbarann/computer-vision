"""Wybór klatek do kalibracji z nagrania z zajęć (output_sequence.mp4).

Dla każdej klatki program próbuje znaleźć siatkę 8x6 rogów (event_corners.py).
Do kalibracji nadają się tylko klatki, na których plansza ruszała się wolno:
linie są wtedy cienkie i proste, a pasma białych i niebieskich zdarzeń prawie
się pokrywają. Przy szybkim ruchu (zwłaszcza obrocie) linie są faliste.

Z klatek spełniających te warunki wybrałem ręcznie 18 (lista SELECTED) tak,
żeby plansza była w różnych miejscach kadru, w różnej odległości i pod różnymi
kątami. Z serii prawie identycznych klatek (np. 135-137) brałem jedną.
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

import event_corners as ec

VIDEO = "output_sequence.mp4"
IMGS_DIR = Path("imgs")
OUT_DIR = Path("output/selection")
MAX_POL_SHIFT = 1.5   # px, połowa odstępu między pasmami dwóch polaryzacji

SELECTED = [15, 22, 29, 39, 63, 73, 97, 109, 123, 128, 131, 136, 142, 155,
            227, 250, 259, 272]

IMGS_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

parser = argparse.ArgumentParser(description="Wybór klatek kalibracyjnych z nagrania z zajęć.")
parser.add_argument("--video", default=VIDEO, help="Ścieżka do nagrania (domyślnie output_sequence.mp4)")
args = parser.parse_args()
cap = cv2.VideoCapture(args.video)
if not cap.isOpened():
    parser.error(f"nie można otworzyć nagrania {args.video}")
fps = cap.get(cv2.CAP_PROP_FPS)

# Siatka na każdej klatce. W pamięci zostają tylko wybrane obrazy.
frames = {}
rows = []
corners_all = {}
i = -1
while True:
    ok, frame = cap.read()
    if not ok:
        break
    i += 1
    if frame.shape[:2] != (720, 1280):
        parser.error(f"klatka {i} ma rozmiar {frame.shape[1]}x{frame.shape[0]}, oczekiwano 1280x720")
    if i in SELECTED:
        frames[i] = frame
    seeds = ec.auto_seeds(frame)
    if seeds is None:
        rows.append({"frame": i, "grid_found": 0})
        continue
    corners, info = ec.refine_corners(frame, seeds, return_info=True)
    shift = np.abs(info["row_shift"] + info["col_shift"]).max()
    resid = np.nanmax(info["row_resid"] + info["col_resid"])
    count = min(info["row_count"] + info["col_count"])
    square = np.median(np.linalg.norm(np.diff(corners.reshape(6, 8, 2), axis=1), axis=2))
    good = info["ok"] and shift < MAX_POL_SHIFT
    corners_all[i] = corners
    rows.append({"frame": i, "grid_found": 1, "lines_ok": int(info["ok"]),
                 "polarity_shift_px": round(float(shift), 2), "line_resid_px": round(float(resid), 2),
                 "min_events_per_line": count, "square_px": round(float(square), 1),
                 "x_min": round(float(corners[:, 0].min())), "x_max": round(float(corners[:, 0].max())),
                 "y_min": round(float(corners[:, 1].min())), "y_max": round(float(corners[:, 1].max())),
                 "good": int(good)})
cap.release()
print(f"{args.video}: {len(rows)} klatek 1280x720, {fps:.2f} fps")
missing = [i for i in SELECTED if i not in corners_all]
if missing:
    parser.error(f"w nagraniu brakuje klatek lub siatki szachownicy w klatkach {missing}")

fields = ["frame", "grid_found", "lines_ok", "polarity_shift_px", "line_resid_px",
          "min_events_per_line", "square_px", "x_min", "x_max", "y_min", "y_max", "good"]
with open(OUT_DIR / "candidates.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)

# rogi wszystkich wykrytych klatek (do porównania wariantów w validate_calibration.py)
with open(OUT_DIR / "corners_all.json", "w") as f:
    json.dump({str(r["frame"]): {"good": r["good"], "corners": corners_all[r["frame"]].round(3).tolist()}
               for r in rows if r["grid_found"]}, f)

found = [r for r in rows if r["grid_found"]]
good = [r["frame"] for r in found if r["good"]]
print(f"Siatka znaleziona na {len(found)} klatkach, w tym {len(good)} z wolnym ruchem planszy:")
print("  ", good)

# 3. Zapis wybranych klatek
bad = [i for i in SELECTED if i not in good]
if bad:
    print(f"[UWAGA] Klatki {bad} nie spełniają kryteriów.")
for i in SELECTED:
    cv2.imwrite(str(IMGS_DIR / f"frame_{i:05d}.png"), frames[i], [cv2.IMWRITE_PNG_COMPRESSION, 9])
print(f"Zapisano {len(SELECTED)} klatek do {IMGS_DIR}/")

# 4. Rysunki: położenie planszy na wybranych klatkach i miniatury
fig, ax = plt.subplots(figsize=(8, 4.6))

for i in SELECTED:
    c = corners_all[i].reshape(6, 8, 2)
    outline = np.vstack([c[0], c[1:, -1], c[-1, ::-1], c[-2::-1, 0]])
    ax.fill(outline[:, 0], outline[:, 1], color="#2a78d6", alpha=0.12, lw=0)
    ax.plot(np.r_[outline[:, 0], outline[0, 0]], np.r_[outline[:, 1], outline[0, 1]],
            color="#2a78d6", lw=1)
    ax.text(c[:, :, 0].mean(), c[:, :, 1].mean(), str(i), ha="center", va="center",
            fontsize=8, color="#0b0b0b")
ax.set_xlim(0, 1280)
ax.set_ylim(720, 0)
ax.set_aspect("equal")
ax.set_title("Selected frames: area covered by the 48 corners (frame numbers inside)",
             color="#0b0b0b", fontsize=11, loc="left")
ax.set_xlabel("x [px]", color="#52514e")
ax.set_ylabel("y [px]", color="#52514e")
ax.grid(True, color="#e1e0d9", linewidth=0.8)
ax.set_axisbelow(True)
ax.tick_params(colors="#898781", labelcolor="#52514e")
for side in ax.spines:
    ax.spines[side].set_color("#c3c2b7")
fig.tight_layout()
fig.savefig(OUT_DIR / "coverage.png", dpi=150)

tiles = []
for i in SELECTED:
    t = ec.draw_corners(frames[i], corners_all[i])
    t = cv2.resize(t, (320, 180), interpolation=cv2.INTER_AREA)
    cv2.putText(t, f"{i}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
    tiles.append(t)
while len(tiles) % 6:
    tiles.append(np.zeros_like(tiles[0]))
sheet = np.vstack([np.hstack(tiles[r:r + 6]) for r in range(0, len(tiles), 6)])
cv2.imwrite(str(OUT_DIR / "selected_frames.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
print(f"Rysunki w {OUT_DIR}/")
