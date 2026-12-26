# Lab 06 · Spatiotemporal attention on poses

The [notebook](lab06.ipynb) trains [STSA-Net](STSANet.py) to predict one of 16 actions. Spatial attention connects the 17 joints within a frame. Temporal attention connects successive observations of each joint.

The [data loader](pose_data.py) uses 32-frame windows with stride 16. It skips incomplete windows and changes of label. Coordinates retain their original scale and zero-valued positions remain in the input. Whole recordings go into either training (18 recordings, 4,159 windows) or validation (4 recordings, 594 windows).

## Validation results

Training ran for 25 epochs. Epoch 14 had the lowest validation loss (0.3013). The selected checkpoint classified **546 of 594 validation windows** correctly, giving 91.92% accuracy and 87.92% macro-F1. The most frequent training class accounted for 35.69% of validation windows.

![Training and validation loss and accuracy over 25 epochs.](results/learning_curves.png)

The same validation set determined checkpoint selection and the reported score. The [confusion matrix](results/class_recall.png) shows that the model predicted class 8 for 7 of the 23 class 9 windows. See the [metrics and training history](results/metrics.json) for all classes.

## Run

Use Python 3.12 and run from this directory. Place the original pose and label CSVs under `RB_students_CV_2026/label_yolo_csv/` in `yolo_pose_csv/` and `label/`, respectively.

```bash
uv sync --frozen
uv run --frozen jupyter lab lab06.ipynb
```

Run the notebook in order. It selects CUDA, MPS or CPU and writes the selected checkpoint to `outputs/notebook/stsanet.pt`. Set `SMOKE_TEST = True` for a one-epoch pipeline check on two recordings. That run uses a separate checkpoint.

After a full run, use `uv run --frozen python evaluate.py` to [evaluate the saved model](evaluate.py) on the original validation split. The notebook is published with outputs cleared because a local run prints recording names and file paths.
