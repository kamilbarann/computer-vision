# Lab 02 · Object localization and pose detection

## Bounding boxes on synthetic images

A [two-head CNN](Object_Localization_with_pytorch.py) predicts the emoji class and the location of a fixed-size box on a 144 × 144 canvas. The validation set has 512 fixed examples. The checkpoint selection criterion is mean intersection over union (IoU).

| Run | Box loss weight | Steps per epoch | Epochs run | Best epoch | Validation IoU |
|---|---:|---:|---:|---:|---:|
| baseline | 1 | 64 | 5 | 2 | 0.5059 |
| w10 | 10 | 64 | 10 | 9 | 0.7953 |
| long | 1 | 256 | 20 | 20 | **0.8376** |
| long_w10 | 10 | 256 | 7 | 2 | 0.7784 |

The [long run](results/training_curves.png) reached 100% classification accuracy on the validation examples. The [test script](Object_Localization_test.py) checks localization with six emoji images, five of which were absent from training. The class head can only predict a training class, so the box overlap is the useful measure for unseen images.

![Six test examples with ground truth in green, predicted boxes in red and individual IoU scores.](results/test_predictions.png)

[Full experiment log](results/experiments.csv) · [Model summary](model_summary.txt)

## Pose detection on the Go2 camera

The [YOLO benchmark](Skeleton_Detection_YOLO.py) records the share of frames with at least one person detection. This measures detection frequency. Measuring recall would require labeled people in each frame.

| Model | Frames with a detection | Keypoints per detection | Time per frame |
|---|---:|---:|---:|
| YOLO26n-pose | 87.3% | 5.3 | 13.9 ms |
| YOLO26s-pose | 87.8% | 5.7 | 19.9 ms |
| YOLO26m-pose | 87.1% | 5.7 | 31.9 ms |

The [per-keypoint plot](results/keypoint_visibility.png) counts joints above 0.5 confidence. Head keypoints cleared that threshold less than 5% of the time for all three models. See the [complete measurements](results/yolo_pose.csv).

## Run

From this directory, train the model before running the localization test. The best checkpoint is written to `models/long.pt`.

```bash
uv sync --frozen
uv run --frozen python Object_Localization_with_pytorch.py --run-name long --steps-per-epoch 256 --epochs 20 --patience 5
uv run --frozen python Object_Localization_test.py --model models/long.pt
```

For the separate pose benchmark, place the Go2 PNG frames in `data/go2/imgs/` and run `uv run --frozen python Skeleton_Detection_YOLO.py`. Ultralytics downloads missing weights on first use. Local figures and model files are separate from the [saved results](results/).
