"""Rysunki do sprawozdania (output/figures).

Wymaga wcześniejszego uruchomienia select_frames.py, annotate_event.py --batch,
calibrate_event.py, validate_calibration.py i panorama.py.
"""

import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

import event_corners as ec

OUT_DIR = Path("output/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CAL_COLOR = "#2a78d6"
NOM_COLOR = "#eb6834"
THIRD_COLOR = "#1baf7a"
NEUTRAL_COLOR = "#52514e"
TEXT_COLOR = "#0b0b0b"
MUTED_COLOR = "#898781"
GRID_COLOR = "#e1e0d9"
AXIS_COLOR = "#c3c2b7"


def style_axis(ax, title, xlabel, ylabel, grid_axis="both"):
    """Recessive axes and grid, so the data carries the visual weight."""
    ax.set_title(title, color=TEXT_COLOR, fontsize=11, loc="left")
    ax.set_xlabel(xlabel, color=NEUTRAL_COLOR)
    ax.set_ylabel(ylabel, color=NEUTRAL_COLOR)
    ax.grid(True, axis=grid_axis, color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED_COLOR, labelcolor=NEUTRAL_COLOR)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS_COLOR)


def image_axis(ax, img, title):
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), interpolation="nearest")
    ax.set_title(title, color=TEXT_COLOR, fontsize=10, loc="left")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(AXIS_COLOR)


def read_frame(i):
    for folder in ("imgs", "data/frames"):
        path = Path(folder) / f"frame_{i:05d}.png"
        if path.exists():
            img = cv2.imread(str(path))
            if img is not None:
                return img
    cap = cv2.VideoCapture("output_sequence.mp4")
    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise FileNotFoundError(f"Brak klatki {i} w imgs/, data/frames/ i output_sequence.mp4")
    return frame


def draw_fit(img, info, corners, x0, y0, x1, y1, scale):
    """Wycinek z dopasowanymi liniami (zielone, różowe) i rogami (czerwone)."""
    crop = cv2.resize(img[y0:y1, x0:x1], None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    for lines, color in ((info["rows"], (0, 255, 0)), (info["cols"], (255, 0, 255))):
        for L in lines:
            p = (L.point(np.linspace(-700, 700, 2800)) - [x0, y0] + 0.5) * scale
            cv2.polylines(crop, [np.round(p * 16).astype(np.int32).reshape(-1, 1, 2)], False,
                          color, max(1, scale // 4), cv2.LINE_AA, 4)
    for p in (corners - [x0, y0] + 0.5) * scale:
        cv2.circle(crop, tuple(np.round(p * 16).astype(int)), max(3, scale) * 16, (0, 0, 255), -1,
                   cv2.LINE_AA, 4)
    return crop


cal = json.load(open("output/calibration.json"))
val = json.load(open("output/validation.json"))
K = np.array(cal["K"])
D = np.array(cal["D"]).reshape(4, 1)

# 1. Klatka eventowa: wolny i szybki ruch planszy
slow, fast = read_frame(142), read_frame(57)
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), gridspec_kw={"width_ratios": [1.78, 1, 1]})
image_axis(axes[0], slow, "Frame 142 (whole image)")
image_axis(axes[1], cv2.resize(slow[330:400, 560:630], None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST),
           "Frame 142, slow motion (zoom)")
image_axis(axes[2], cv2.resize(fast[120:190, 240:310], None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST),
           "Frame 57, fast motion (zoom)")
fig.tight_layout()
fig.savefig(OUT_DIR / "event_frames.png", dpi=150)
plt.close(fig)

# 2. Metoda: pola planszy, dopasowane linie, zbliżenie na róg
img = slow
ev, pol = ec.event_map(img)
cent, area = ec.detect_cells(ev)
seeds = ec.auto_seeds(img)
corners, info = ec.refine_corners(img, seeds, return_info=True)
x0, y0, x1, y1 = 470, 245, 735, 565
cells_vis = cv2.cvtColor((ev[y0:y1, x0:x1] * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
cells_vis = cv2.resize(cells_vis, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
for c in cent:
    if x0 < c[0] < x1 and y0 < c[1] < y1:
        cv2.circle(cells_vis, tuple(((c - [x0, y0]) * 2).astype(int)), 5, (214, 120, 42), -1)
for p in seeds:
    cv2.drawMarker(cells_vis, tuple(((p - [x0, y0]) * 2).astype(int)), (52, 104, 235),
                   cv2.MARKER_CROSS, 22, 3)
fit_vis = draw_fit(img, info, corners, x0, y0, x1, y1, 2)
k = 20                                        # róg nr 21, zbliżenie 8x
cx, cy = np.round(corners[k]).astype(int)
zoom = draw_fit(img, info, corners[k:k + 1], cx - 18, cy - 18, cx + 18, cy + 18, 8)
fig, axes = plt.subplots(1, 3, figsize=(12, 4.9), gridspec_kw={"width_ratios": [1, 1, 1.2]},
                         layout="constrained")
image_axis(axes[0], cells_vis, "Event map, square centres, seeds 1/8/41/48")
image_axis(axes[1], fit_vis, "Fitted lines and the 48 corners")
image_axis(axes[2], zoom, "Corner 21, zoom 8x")
fig.savefig(OUT_DIR / "method.png", dpi=150)
plt.close(fig)

# 3. Błędy reprojekcji klatek: kalibracja i walidacja, parametry z kalibracji i nominalne
rows = val["per_frame"]
labels = [str(r["frame"]) for r in rows]
x = np.arange(len(rows)).astype(float)
x[[r["set"] == "walidacja" for r in rows]] += 1.0            # odstęp między zestawami
fig, ax = plt.subplots(figsize=(12, 3.8))
w = 0.38
ax.bar(x - w / 2 - 0.01, [r["rms_calibrated"] for r in rows], w, color=CAL_COLOR, label="calibrated K, D")
ax.bar(x + w / 2 + 0.01, [r["rms_nominal"] for r in rows], w, color=NOM_COLOR,
       label="nominal (f = 370.4 px, centre of the sensor, D = 0)")
ax.axhline(0.5, color=NEUTRAL_COLOR, linestyle="--", linewidth=1)
ax.text(x[0] - 0.9, 0.51, "0.5 px", va="bottom", ha="left", color=NEUTRAL_COLOR, fontsize=9)
n_cal = sum(r["set"] == "kalibracja" for r in rows)
ax.text(np.mean(x[:n_cal]), 1.17, "calibration frames (18)", ha="center", color=NEUTRAL_COLOR)
ax.text(np.mean(x[n_cal:]), 1.17, "validation frames (12)", ha="center", color=NEUTRAL_COLOR)
ax.set_xticks(x, labels, fontsize=8)
ax.set_ylim(0, 1.25)
style_axis(ax, "Reprojection error per frame (pose fitted per frame, intrinsics fixed)",
           "frame", "RMS [px]", grid_axis="y")
ax.legend(frameon=False, labelcolor=NEUTRAL_COLOR, loc="upper left", fontsize=9,
          bbox_to_anchor=(0.0, 0.93))
fig.tight_layout()
fig.savefig(OUT_DIR / "reprojection_errors.png", dpi=150)
plt.close(fig)

# 4. Model obiektywu: promień na obrazie w funkcji kąta padania
f_nom = 1.8 / 0.00486
theta = np.radians(np.linspace(0, 92.5, 400))
k1, k2, k3, k4 = D.flatten()
fx = K[0, 0]
r_cal = fx * theta * (1 + k1 * theta ** 2 + k2 * theta ** 4 + k3 * theta ** 6 + k4 * theta ** 8)
r_nom = f_nom * theta
with np.errstate(over="ignore", invalid="ignore"):
    r_pin = np.where(theta < np.radians(80), fx * np.tan(theta), np.nan)
# największy kąt padania wśród rogów z kalibracji
pts = np.concatenate([np.loadtxt(f"csv/frame_{i:05d}.csv", delimiter=",") for i in val["calib_frames"]])
und = cv2.fisheye.undistortPoints(pts.reshape(-1, 1, 2).astype(np.float64), K, D).reshape(-1, 2)
theta_max = np.degrees(np.arctan(np.linalg.norm(und, axis=1)).max())
deg = np.degrees(theta)
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
ax = axes[0]
ax.plot(deg, r_cal, color=CAL_COLOR, lw=2, label="calibrated (KB4 model)")
ax.plot(deg, r_nom, color=NOM_COLOR, lw=2, linestyle="--", label="ideal f-theta, f = 370.4 px")
ax.plot(deg, r_pin, color=THIRD_COLOR, lw=2, linestyle=":", label="pinhole, f tan(theta)")
ax.axvspan(theta_max, 92.5, color=GRID_COLOR, alpha=0.6, lw=0)
ax.text(theta_max + 1, 40, "no corners\nin this range", color=NEUTRAL_COLOR, fontsize=9)
ax.set_ylim(0, 800)
ax.set_xlim(0, 92.5)
style_axis(ax, "Image radius vs. angle of incidence", "angle of incidence theta [deg]", "radius r [px]")
ax.legend(frameon=False, labelcolor=NEUTRAL_COLOR, loc="upper left", fontsize=9)
ax = axes[1]
ax.plot(deg, r_cal - r_nom, color=CAL_COLOR, lw=2)
ax.axhline(0, color=AXIS_COLOR, lw=1)
ax.axvspan(theta_max, 92.5, color=GRID_COLOR, alpha=0.6, lw=0)
ax.set_xlim(0, 92.5)
style_axis(ax, "Calibrated minus ideal f-theta (f = 370.4 px)", "angle of incidence theta [deg]",
           "difference [px]")
fig.tight_layout()
fig.savefig(OUT_DIR / "lens_model.png", dpi=150)
plt.close(fig)
print(f"Największy kąt padania wśród rogów: {theta_max:.1f} deg")
for t in (30, 60, theta_max, 92.5):
    tr = np.radians(t)
    rc = fx * tr * (1 + k1 * tr ** 2 + k2 * tr ** 4 + k3 * tr ** 6 + k4 * tr ** 8)
    print(f"  theta = {t:5.1f} deg: r_kalib = {rc:6.1f} px, r_nominal = {f_nom * tr:6.1f} px, "
          f"różnica {rc - f_nom * tr:+.1f} px")

# 5. Panoramy
pan_dir = Path("output/panorama")
fr97 = read_frame(97)
fig, axes = plt.subplots(2, 2, figsize=(12, 7))
image_axis(axes[0, 0], fr97, "Input fisheye frame 97")
image_axis(axes[0, 1], cv2.imread(str(pan_dir / "frame_00097_panorama.png")), "Cylindrical panorama 185 deg")
image_axis(axes[1, 0], cv2.imread(str(pan_dir / "frame_00097_perspective.png")),
           "Perspective image, 150 deg horizontal FOV")
image_axis(axes[1, 1], cv2.imread(str(pan_dir / "frame_00097_panorama_lab_code.png")),
           "Panorama with the code from class (Y = y_cyl)")
fig.tight_layout()
fig.savefig(OUT_DIR / "panorama_frame97.png", dpi=130)
plt.close(fig)

if (pan_dir / "monitor_panorama.png").exists():
    fig, axes = plt.subplots(1, 3, figsize=(12, 2.6))
    image_axis(axes[0], cv2.imread("data/calib_evk4_d435/04/im_00027.png"), "Input (chessboard on a monitor)")
    image_axis(axes[1], cv2.imread(str(pan_dir / "monitor_panorama.png")), "Cylindrical panorama")
    image_axis(axes[2], cv2.imread(str(pan_dir / "monitor_perspective.png")), "Perspective, 150 deg")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "panorama_monitor.png", dpi=130)
    plt.close(fig)

print(f"Rysunki zapisane w {OUT_DIR}/")
