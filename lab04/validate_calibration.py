"""Sprawdzenie kalibracji na klatkach, których nie użyłem do jej wyznaczenia.

1. Błąd reprojekcji na klatkach walidacyjnych: dobre klatki z select_frames.py
   (wolny ruch planszy), które nie weszły do zestawu kalibracyjnego. K i D są
   stałe, dla każdej klatki szukam tylko położenia planszy (cv2.fisheye.solvePnP).
2. To samo dla parametrów nominalnych z instrukcji (f = 1.8 mm / 4.86 um,
   punkt główny w środku matrycy, D = 0).
3. Kalibracje porównawcze: rogi bez składnika polaryzacji w modelu linii, punkty
   zaokrąglone do pełnych pikseli (jak zapisywał oryginalny annotator), wszystkie
   dobre klatki, wszystkie wykryte klatki razem z klatkami z szybkim ruchem.
"""

import glob
import json
import os
from pathlib import Path

import cv2
import numpy as np

import event_corners as ec

CAL_JSON = "output/calibration.json"
CORNERS_JSON = "output/selection/corners_all.json"
OUT_JSON = "output/validation.json"

objp = np.zeros((1, 48, 3), np.float64)
objp[0, :, :2] = np.mgrid[0:8, 0:6].T.reshape(-1, 2) * 0.04

cal = json.load(open(CAL_JSON))
K = np.array(cal["K"])
D = np.array(cal["D"]).reshape(4, 1)
f_nom = 1.8 / 0.00486
K_nom = np.array([[f_nom, 0, 640.0], [0, f_nom, 360.0], [0, 0, 1]])
D_nom = np.zeros((4, 1))

calib_frames = [int(os.path.basename(p)[6:11]) for p in sorted(glob.glob("csv/*.csv"))]
calib_pts = {i: np.loadtxt(f"csv/frame_{i:05d}.csv", delimiter=",") for i in calib_frames}
detected = {int(k): v for k, v in json.load(open(CORNERS_JSON)).items()}
val_frames = [i for i, v in sorted(detected.items()) if v["good"] and i not in calib_frames]
fast_frames = [i for i, v in sorted(detected.items()) if not v["good"]]
pts_all = {i: np.array(v["corners"]) for i, v in detected.items()}
pts_all.update(calib_pts)

# te same klatki i te same 4 rogi startowe, ale linie bez składnika polaryzacji
pts_nopol = {}
for i in calib_frames:
    img = cv2.imread(f"imgs/frame_{i:05d}.png")
    seeds = np.loadtxt(f"seeds/frame_{i:05d}.csv", delimiter=",")
    pts_nopol[i] = ec.refine_corners(img, seeds, use_polarity=False)


def frame_rms(pts, K, D):
    """RMS reprojekcji jednej klatki przy stałych K, D (szukane jest tylko położenie planszy)."""
    _, rvec, tvec = cv2.fisheye.solvePnP(objp.reshape(-1, 3), pts.reshape(-1, 1, 2), K, D)
    proj, _ = cv2.fisheye.projectPoints(objp, rvec, tvec, K, D)
    err = np.linalg.norm(proj.reshape(-1, 2) - pts, axis=1)
    return float(np.sqrt(np.mean(err ** 2)))


def calibrate(frames, rounding=False, source=None):
    source = pts_all if source is None else source
    imgs = [np.round(source[i]) if rounding else source[i] for i in frames]
    imgs = [p.astype(np.float32).reshape(-1, 1, 2) for p in imgs]
    flags = (cv2.fisheye.CALIB_USE_INTRINSIC_GUESS + cv2.fisheye.CALIB_FIX_SKEW +
             cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC)
    rms, K1, D1, _, _ = cv2.fisheye.calibrate(
        [objp.astype(np.float32)] * len(frames), imgs, (1280, 720), K_nom.copy(), D_nom.copy(),
        flags=flags, criteria=(cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 300, 1e-7))
    return rms, K1, D1


def pooled(values):
    return float(np.sqrt(np.mean(np.square(values))))


# 1-2. Błędy na klatkach kalibracyjnych i walidacyjnych
result = {"calib_frames": calib_frames, "val_frames": val_frames, "fast_frames": fast_frames,
          "per_frame": []}
print("Klatka  zestaw        kalibracja [px]  nominalne [px]")
for group, frames in (("kalibracja", calib_frames), ("walidacja", val_frames)):
    for i in frames:
        r_cal = frame_rms(pts_all[i], K, D)
        r_nom = frame_rms(pts_all[i], K_nom, D_nom)
        result["per_frame"].append({"frame": i, "set": group, "rms_calibrated": r_cal,
                                    "rms_nominal": r_nom})
        print(f"{i:5d}   {group:12s}  {r_cal:14.3f}  {r_nom:14.3f}")
for group in ("kalibracja", "walidacja"):
    rc = [r["rms_calibrated"] for r in result["per_frame"] if r["set"] == group]
    rn = [r["rms_nominal"] for r in result["per_frame"] if r["set"] == group]
    result[f"rms_{group}_calibrated"] = pooled(rc)
    result[f"rms_{group}_nominal"] = pooled(rn)
    print(f"RMS ({group}): parametry z kalibracji {pooled(rc):.3f} px, nominalne {pooled(rn):.3f} px")

# 3. Kalibracje porównawcze
variants = [
    ("wybrane klatki (wynik)", calib_frames, False, None),
    ("wybrane klatki, bez polaryzacji", calib_frames, False, pts_nopol),
    ("wybrane klatki, punkty całkowite", calib_frames, True, None),
    ("wszystkie klatki z wolnym ruchem", calib_frames + val_frames, False, None),
    ("wszystkie wykryte klatki", calib_frames + val_frames + fast_frames, False, None),
]
manual_points = {
    frame: np.loadtxt(path, delimiter=",")
    for frame in calib_frames
    if (path := Path(f"csv_manual/frame_{frame:05d}.csv")).is_file()
}
if len(manual_points) >= 5:
    manual_frames = sorted(manual_points)
    result["manual_frames"] = manual_frames
    variants.extend([
        ("ręczne rogi", manual_frames, False, manual_points),
        ("te same klatki po dopasowaniu", manual_frames, False, None),
    ])
result["variants"] = []
print("\nWariant                               klatki  RMS [px]  fx      fy      cx      cy      walidacja [px]")
for name, frames, rounding, source in variants:
    rms, K1, D1 = calibrate(sorted(frames), rounding, source)
    val = pooled([frame_rms(pts_all[i], K1, D1) for i in val_frames]) if not set(val_frames) & set(frames) else None
    result["variants"].append({"name": name, "n": len(frames), "rms": rms, "K": K1.tolist(),
                               "D": D1.flatten().tolist(), "val_rms": val})
    val_txt = f"{val:.3f}" if val is not None else "-"
    print(f"{name:36s}  {len(frames):6d}  {rms:8.3f}  {K1[0, 0]:6.1f}  {K1[1, 1]:6.1f}  "
          f"{K1[0, 2]:6.1f}  {K1[1, 2]:6.1f}  {val_txt}")

with open(OUT_JSON, "w") as f:
    json.dump(result, f, indent=2)
print(f"\nZapisano {OUT_JSON}")
