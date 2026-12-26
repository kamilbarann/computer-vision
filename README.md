# Computer Vision

Six labs from the Computer Vision course at AGH University of Krakow. The experiments cover object localization, pose estimation across camera projections, fisheye calibration and action recognition in video.

![Five estimated poses in a panoramic frame, drawn from keypoints only. One pose spans the left and right edges.](lab03/results/panorama_poses.png)

*The arm at the far right belongs to the pose at the far left. [Lab 03](lab03/) extends the panorama before detection, then wraps the keypoints back into the original image.*

| Lab | Experiment | Saved results |
|---|---|---|
| [02 · Localization](lab02/) | Train a two-head CNN and benchmark three YOLO26 pose models on robot camera frames. | [Box predictions](lab02/results/test_predictions.png) · [YOLO timings](lab02/results/yolo_pose.csv) |
| [03 · Pose estimation](lab03/) | Handle the panorama seam and combine eight rotated views of an omnidirectional image. | [Detections by view](lab03/results/detections.csv) |
| [04 · Camera calibration](lab04/) | Fit a KB4 fisheye model to event-camera observations and build a 185° cylindrical panorama. | [Calibration](lab04/results/calibration.json) · [Validation](lab04/results/validation.json) |
| [05 · Skeleton graphs](lab05/) | Model joint positions and motion with spatiotemporal graph convolutions. | [Test metrics](lab05/results/metrics.json) |
| [06 · Pose attention](lab06/) | Train STSA-Net with spatial and temporal attention on skeleton sequences. | [Validation metrics](lab06/results/metrics.json) · [Learning curves](lab06/results/learning_curves.png) |
| [07 · Binary masks](lab07/) | Classify actions from silhouettes and test on people held out from training. | [Test metrics](lab07/results/test_metrics.json) |

## Fisheye calibration on event frames

The [corner detector](lab04/event_corners.py) starts with four corner estimates and fits the chessboard lines to events of both polarities. Their intersections give 48 subpixel observations per frame.

![Chessboard events and four seeds, fitted grid lines with 48 intersections, and an eightfold zoom on one corner.](lab04/results/method.png)

Fitting the camera on 18 frames gave a reprojection RMS of **0.400 px**. On a separate set of 12 frames, the fitted model reduced pooled RMS from **0.626 to 0.512 px** relative to the nominal lens parameters. Error fell on 11 of the 12 frames. Frame 25 still exceeded one pixel with either model.

![Reprojection error for nominal and calibrated camera parameters on each held-out frame. Frame 144 is the only one with a small increase.](lab04/results/reprojection.png)

The [18 sets of corner coordinates](lab04/csv/) are enough to rerun the camera fit and generate the panorama maps. The [full procedure](lab04/README.md) also covers frame selection and validation.

## Action recognition

Each row reports one experiment. The evaluation splits, window lengths and label sets differ, so the scores do not establish which architecture is best.

| Model | Evaluation | Correct windows | Accuracy | Macro-F1 | Confusion matrix |
|---|---|---:|---:|---:|---|
| ST-GCN variant | Test · held-out recording groups | 463 / 501 | 92.42% | 0.926 | [16 actions](lab05/results/class_recall.png) |
| STSA-Net | Validation · held-out recordings | 546 / 594 | 91.92% | 0.879 | [16 actions](lab06/results/class_recall.png) |
| Mask CNN | Test · held-out people | 5,415 / 8,782 | 61.66% | 0.468 | [16 actions + background](lab07/results/class_recall.png) |

![Eleven binary silhouettes sampled every four frames from a 41-frame window.](lab07/results/window.png)

The mask CNN assigns one label to each 41-frame window. On [windows with a single label](lab07/results/test_metrics.json), accuracy reached **69.40%**. It fell to **53.02%** on windows spanning multiple labels. Those windows account for 4,151 of the 8,782 test cases.

## Running the labs

Start with [Lab 04](lab04/) to reproduce a result without the original video. From the repository root, with Python 3.12 and `uv` installed, run

```bash
cd lab04
uv sync --frozen
uv run --frozen python calibrate_event.py
```

Each lab has its own setup instructions. Labs 02, 03, 04 and 06 use separate `uv` environments. Labs 05 and 07 use `requirements.txt`. The repository includes saved measurements and selected figures. Original recordings, participant identifiers, frame-level pose files, prediction logs and trained weights stay local.
