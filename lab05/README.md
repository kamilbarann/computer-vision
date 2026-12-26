# Lab 05 · Action recognition with skeleton graphs

The [ST-GCN variant](st_gcn_actions.py) combines features from neighboring joints and applies temporal convolutions over 48 frames. Each of the 17 joints has seven input features covering position relative to the hips, velocity, hip displacement and a visibility flag.

![Four snapshots from one 48-frame skeleton window, displayed without camera imagery.](results/skeleton.png)

The [window builder](pose_windows.py) uses a stride of 16 frames and keeps only single-action windows. It groups recordings by filename prefix before splitting, so related recordings stay together.

| Split | Recordings | Windows |
|---|---:|---:|
| Training | 12 | 1,367 |
| Validation | 4 | 513 |
| Test | 4 | 501 |

## Test results

The checkpoint with the highest validation macro-F1 came from epoch 17 of 18. It classified **463 of 501 windows** correctly (92.42% accuracy, 92.57% macro-F1, 92.37% balanced accuracy). Always predicting the most frequent training class gave 33.53% accuracy on the same test split.

The largest error was predicting class 1 for 12 of the 30 examples of class 15. The [saved metrics](results/metrics.json) include raw counts and the training history.

![Test predictions normalized by true class. The main off-diagonal cell is class 15 predicted as class 1.](results/class_recall.png)

## Run

Place `yolo_data_csv.zip` in this directory. The loader reads matching files in `label/` and `yolo_pose_csv/` directly from the archive.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python st_gcn_actions.py --output output
python st_gcn_actions.py --checkpoint output/st_gcn.pt
python report_figures.py
```

The [figure script](report_figures.py) needs the local training output with recording names. The published summary keeps only counts for each split.
