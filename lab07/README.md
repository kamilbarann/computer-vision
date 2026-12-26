# Lab 07 · Action recognition from binary masks

The [CNN](train.py) receives 11 silhouettes sampled every fourth frame from a 41-frame window. The [loader](mask_windows.py) advances five frames at a time and assigns the most frequent label across all 41 frames. There are 16 action classes plus class 0 for background or unlabeled frames.

![A single action window represented by 11 low-resolution masks.](results/window.png)

## Generalization to unseen people

People are disjoint across training (12), validation (3) and test (4). The best validation macro-F1 occurred at [epoch 3 of 20](results/history.json). On 8,782 test windows, the model reached **61.66% accuracy**, 49.10% balanced accuracy and 46.78% macro-F1. A majority-class baseline scored 35.97% accuracy.

| Test window | Correct | Total | Accuracy |
|---|---:|---:|---:|
| One label throughout | 3,214 | 4,631 | 69.40% |
| Multiple labels | 2,201 | 4,151 | 53.02% |

The [test breakdown](results/test_metrics.json) shows a 16.38 percentage point gap. The class distribution also matters. Background accounts for 3,159 windows, and the model predicted background on 253 examples of class 1.

![Row-normalized confusion matrix for 17 classes, including background in the first column.](results/class_recall.png)

## Run

Keep `mask_025.zip`, `mask_025_.zip` and `label.zip` together. The scripts read them directly. These commands assume that the archives are in the current lab directory.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py --data-dir . --output outputs --threads 3
python plot_results.py --output outputs
```

The [plotting script](plot_results.py) also works with the published summaries alone. Run `python plot_results.py --output results` to regenerate the history and confusion plots. To produce a silhouette example locally, pass `--data-dir . --clip NAME` with a recording from the first mask archive containing a full class 13 window.

To evaluate trained weights again, run `python train.py --data-dir . --checkpoint outputs/mask_cnn.pt --output sprawdzenie --threads 3`. Keep the local split file, logs and per-window predictions private.
