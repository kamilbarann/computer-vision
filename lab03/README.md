# Lab 03 · Pose estimation across camera projections

The [pose pipeline](scripts/05_pose_estimation.py) runs YOLO26m-pose on three 1,098-frame recordings. It maps the 17 COCO keypoints of each detection back to the original frame.

| View | Method | Frames with detections | Pose detections |
|---|---|---:|---:|
| Fisheye | Apply the model to the original image. | 988 | 1,761 |
| Omnidirectional | Rotate a circular crop in 45° steps, invert each transform and merge overlapping detections. | 1,097 | 4,796 |
| Panoramic | Append the first eighth of the image to the right edge, then wrap horizontal coordinates. | 1,098 | 5,033 |

These [counts](results/detections.csv) describe model output across different fields of view. Each frame has its own detection indices. A person visible in consecutive frames contributes multiple detections.

![Five poses on the panoramic image plane, rendered from frame 549 without the source image.](results/panorama_poses.png)

The plot shows joints with confidence at least 0.50. It omits long lines across the seam, so parts of the same pose appear on opposite edges.

## Run

Place `cam0_short.avi`, `cam1_short.avi` and `panorama_short.avi` in `data/`. Run from this directory. The scripts request Apple MPS for YOLO inference. On a different backend, select a supported device in the prediction calls.

```bash
uv sync --frozen
mkdir -p models
uv run --frozen python scripts/01_inspect_videos.py
uv run --frozen python scripts/02_yolo_baseline.py
uv run --frozen python scripts/03_panorama_seam.py
uv run --frozen python scripts/04_omni_rotations.py
uv run --frozen python scripts/05_pose_estimation.py
uv run --frozen python scripts/06_anonymization.py
```

Scripts 01–04 inspect individual views and transformations. Script 05 writes one row per detection to `output/keypoints/` and renders local videos. Script 06 uses head keypoints for face blurring. Missed detections can leave faces visible. The repository excludes both source and processed video.
