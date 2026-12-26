# Lab 04 · Event-camera calibration

A Prophesee EVK4 HD camera with a 1280 × 720 sensor and a 1.8 mm fisheye lens captures a moving chessboard. The [calibration](calibrate_event.py) fits the four-coefficient Kannala–Brandt model (KB4) to a grid of 8 × 6 internal corners with 40 mm spacing.

![Subpixel corner fitting from events and grid-line intersections.](results/method.png)

## Reproduce the fit from the included points

Run from this directory. The [18 CSV files](csv/) contain 48 image coordinates each. They suffice for the fit and the [panorama lookup tables](panorama_lut.py).

```bash
uv sync --frozen
uv run --frozen python calibrate_event.py
```

The script saves `K_calibrated.npy`, `D_calibrated.npy`, `map_pan_x.npy`, `map_pan_y.npy` and `output/calibration.json`. Compare the output with the [saved calibration](results/calibration.json). The focal lengths are 365.56 and 366.08 px. The panorama keeps a 185° horizontal field of view and shrinks its vertical range until every map coordinate lies inside the sensor.

## Validation

The [validation script](validate_calibration.py) estimates the board pose for each held-out frame with the camera parameters fixed. It pools squared reprojection errors over the same 12 frames for each model.

| Camera parameters | Frames used to fit | Held-out RMS |
|---|---:|---:|
| Nominal focal length, centered principal point, zero distortion | 0 | 0.626 px |
| Manual corner positions | 5 | 0.641 px |
| Refined corners on the same frames | 5 | 0.535 px |
| Refined corners on the full calibration set | 18 | **0.512 px** |

![Per-frame RMS errors on the 12 validation frames.](results/reprojection.png)

The [variant results](results/validation.json) show why the held-out comparison matters. Rounding the corner coordinates raised the 18-frame fit error from 0.400 to 0.556 px, while held-out RMS changed by less than 0.001 px.

## Rebuild the observations from video

The remaining steps require the original event sequence as `output_sequence.mp4`. Run them in a fresh working copy because annotation writes new coordinates.

```bash
uv run --frozen python select_frames.py
uv run --frozen python annotate_event.py --batch
uv run --frozen python calibrate_event.py
uv run --frozen python validate_calibration.py
uv run --frozen python panorama.py
```

[Frame selection](select_frames.py) produces the images and candidate points used by validation. The [annotator](annotate_event.py) fits grid lines from [four initial corners](seeds/) and supports [manual annotations](csv_manual/) with `--img frame_00097.png --manual`. Press `S` to save, `R` to clear or `Esc` to quit.

[Report figures](report_figures.py) use the local frames and panorama outputs. The optional monitor comparison uses an additional calibration image.
