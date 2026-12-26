# -*- coding: utf-8 -*-
"""
Multi-Output Object Localization and Classification with PyTorch
Dataset: Real Emoji PNG Images with Transparent Backgrounds

Usage (from the lab02 folder):
    uv run python Object_Localization_with_pytorch.py --run-name baseline
    uv run python Object_Localization_with_pytorch.py --help
"""

import os
import sys
import csv
import time
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from PIL import Image, ImageDraw

# OpenMP runtime duplication error (libiomp5md.dll)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


# Device selection: CUDA (NVIDIA) -> MPS (Apple Silicon GPU) -> CPU
if torch.cuda.is_available():
    device = torch.device('cuda')
elif torch.backends.mps.is_available():
    device = torch.device('mps')
else:
    device = torch.device('cpu')
print(f"Using device: {device}")

BATCH_SIZE = 64
EPOCH_SIZE = 64

SEED = 42              # fixed seed -> reproducible runs and comparable plots
VAL_SIZE = 512         # number of images in the fixed validation set
SHOW_PLOTS = False     # True = also open plot windows (each one blocks the script)

# ==========================================
# DATASET CONFIGURATION & PREPROCESSING
# ==========================================

emojis = {
    0: {'name': 'happy', 'file': '1F642.png'},
    1: {'name': 'laughing', 'file': '1F602.png'},
    2: {'name': 'skeptical', 'file': '1F928.png'},
    3: {'name': 'sad', 'file': '1F630.png'},
    4: {'name': 'cool', 'file': '1F60E.png'},
    5: {'name': 'whoa', 'file': '1F62F.png'},
    6: {'name': 'crying', 'file': '1F62D.png'},
    7: {'name': 'puking', 'file': '1F92E.png'},
    8: {'name': 'nervous', 'file': '1F62C.png'}
}

# Pre-load and convert emoji PNG files to RGB with a solid white background
# Resolve the path relative to this script, not the current working directory
BASE_DIR = Path(__file__).resolve().parent
EMOJIS_DIR = BASE_DIR / 'emojis'
FIG_DIR = BASE_DIR / 'figures'
MODELS_DIR = BASE_DIR / 'models'
try:
    for class_id, values in emojis.items():
        img_path = EMOJIS_DIR / values['file']
        png_file = Image.open(img_path).convert('RGBA')
        png_file.load()

        # Create a new white canvas of the same size
        new_file = Image.new("RGB", png_file.size, (255, 255, 255))
        # Paste the emoji using its alpha channel as a mask
        new_file.paste(png_file, mask=png_file.split()[3])
        emojis[class_id]['image'] = new_file
    print("Successfully loaded all emoji source files into memory.")
except FileNotFoundError:
    print(f"\n[CRITICAL ERROR] The directory '{EMOJIS_DIR}' or emoji PNG files were not found.")
    print("Please ensure your working directory contains the 'emojis' folder with files like '1F642.png'.")
    print("Creating mock fallback images so the execution can proceed seamlessly for demonstration purposes...")
    # Fallback placeholder images if directory is missing during laboratory test
    for class_id, values in emojis.items():
        mock_img = Image.new("RGB", (72, 72), (np.random.randint(50,200), np.random.randint(50,200), np.random.randint(50,200)))
        emojis[class_id]['image'] = mock_img

# ==========================================
# HELPER FUNCTIONS & DATA GENERATOR
# ==========================================

def create_example():
    """
    Generates a single training example: a 144x144 white canvas with a random emoji pasted.
    Returns: normalized image array, class ID, and normalized bounding box row/col coordinates.
    """
    class_id = np.random.randint(0, 9)
    image = np.ones((144, 144, 3), dtype=np.uint8) * 255  # White background
    row = np.random.randint(0, 72)
    col = np.random.randint(0, 72)

    # Paste the preprocessed PIL emoji image into the random sub-region grid coordinates
    image[row: row + 72, col: col + 72, :] = np.array(emojis[class_id]['image'])

    # Coordinates adjustment matches original script normalization rules
    return image.astype('uint8'), class_id, (row + 10) / 144, (col + 10) / 144

def plot_bounding_box(image, gt_coords, pred_coords=[], norm=False):
    """
    Draws ground truth (green) and prediction (red) boxes onto the specified image.
    """
    if norm:
        image = (image * 255.).astype('uint8') if image.max() <= 1.0 else image.astype('uint8')

    image_pil = Image.fromarray(image)
    draw = ImageDraw.Draw(image_pil)

    # Draw Green Ground Truth Box
    row, col = gt_coords
    row_px, col_px = int(row * 144), int(col * 144)
    draw.rectangle((col_px, row_px, col_px + 52, row_px + 52), outline='green', width=3)

    # Draw Red Prediction Box
    if len(pred_coords) == 2:
        p_row, p_col = pred_coords
        p_row_px, p_col_px = int(p_row * 144), int(p_col * 144)
        draw.rectangle((p_col_px, p_row_px, p_col_px + 52, p_row_px + 52), outline='red', width=3)

    return np.array(image_pil)

def data_generator(batch_size=16):
    while True:
        x_batch = np.zeros((batch_size, 144, 144, 3))
        y_batch = np.zeros((batch_size, 9))
        bbox_batch = np.zeros((batch_size, 2))

        for i in range(0, batch_size):
            image, class_id, row, col = create_example()
            x_batch[i] = image / 255.0  # Normalize pixel intensities to [0.0, 1.0]
            y_batch[i, class_id] = 1.0  # One-hot encoded labels
            bbox_batch[i] = np.array([row, col])

        yield {'image': x_batch}, {'class_out': y_batch, 'box_out': bbox_batch}

def save_figure(path):
    """Saves the current matplotlib figure to the given path (and optionally shows it)."""
    plt.savefig(path, dpi=150, bbox_inches='tight')
    if SHOW_PLOTS:
        plt.show()
    plt.close()

def plot_dataset_sample(path):
    """Verification step - Plot a generated dataset sample."""
    gen = data_generator(1)
    example, label = next(gen)
    image_check = example['image'][0]
    class_id_check = np.argmax(label['class_out'][0])
    coords_check = label['box_out'][0]

    image_check = plot_bounding_box(image_check, coords_check, norm=True)
    plt.imshow(image_check)
    plt.title(f"Dataset Verification: {emojis[class_id_check]['name']}")
    plt.axis('off')
    save_figure(path)

# ==========================================
# MODEL ARCHITECTURE
# ==========================================
class EmojiDetector(nn.Module):
    def __init__(self):
        super(EmojiDetector, self).__init__()

        layers = []
        in_channels = 3
        for i in range(0, 5):
            out_channels = 2**(4 + i)  # 16, 32, 64, 128, 256
            layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1))
            layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU())
            layers.append(nn.MaxPool2d(2))
            in_channels = out_channels

        self.features = nn.Sequential(*layers)
        self.flatten = nn.Flatten()

        self.fc = nn.Sequential(
            nn.Linear(256 * 4 * 4, 256),
            nn.ReLU()
        )

        self.class_out = nn.Linear(256, 9)
        self.box_out = nn.Linear(256, 2)

        # WYWOŁANIE INICJALIZACJI WAG
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                # Keras Conv2D i Linear uzywaja domyslnie Xavier Uniform
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        x = self.features(x)
        x = self.flatten(x)
        x = self.fc(x)

        class_logits = self.class_out(x)
        box_preds = self.box_out(x)

        return class_logits, box_preds

# ==========================================
# CRITERIA & METRIC DEFINITIONS
# ==========================================

class_criterion = nn.CrossEntropyLoss()
box_criterion = nn.MSELoss()

def calculate_iou(y_true, y_pred):
    """
    Computes batch-wise IoU (Intersection over Union) using PyTorch tensors.
    """
    def get_box(y):
        rows, cols = y[:, 0], y[:, 1]
        rows, cols = rows * 144, cols * 144
        y1, y2 = rows, rows + 52
        x1, x2 = cols, cols + 52
        return x1, y1, x2, y2

    gt_x1, gt_y1, gt_x2, gt_y2 = get_box(y_true)
    p_x1, p_y1, p_x2, p_y2 = get_box(y_pred)

    i_x1 = torch.max(gt_x1, p_x1)
    i_y1 = torch.max(gt_y1, p_y1)
    i_x2 = torch.min(gt_x2, p_x2)
    i_y2 = torch.min(gt_y2, p_y2)

    i_w = torch.clamp(i_x2 - i_x1, min=0)
    i_h = torch.clamp(i_y2 - i_y1, min=0)
    i_area = i_w * i_h

    gt_area = torch.abs(gt_x2 - gt_x1) * torch.abs(gt_y2 - gt_y1)
    p_area = torch.abs(p_x2 - p_x1) * torch.abs(p_y2 - p_y1)
    u_area = gt_area + p_area - i_area

    iou = i_area / (u_area + 1e-7)
    return torch.mean(iou).item()

def calculate_accuracy(y_true, class_logits):
    """
    Fraction of samples whose predicted class matches the one-hot label.
    """
    return (class_logits.argmax(dim=1) == y_true.argmax(dim=1)).float().mean().item()

# ==========================================
# SAVING & LOADING THE TRAINED MODEL
# ==========================================

def save_model(model, path, **metadata):
    """
    Saves the trained weights together with what is needed to use them later:
    class names (output index -> emoji name) and training metadata
    (config, epoch, validation scores). Weights are moved to CPU,
    so the file can be loaded on any device.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        'model_state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
        'class_names': [emojis[i]['name'] for i in sorted(emojis)],
        **metadata,
    }
    torch.save(checkpoint, path)

def load_model(path, map_location='cpu'):
    """
    Rebuilds EmojiDetector from a file written by save_model().
    Returns the model (in eval mode) and the whole checkpoint dictionary.
    """
    checkpoint = torch.load(path, map_location=map_location)
    model = EmojiDetector()
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model, checkpoint

# ==========================================
# VALIDATION & TRAINING CURVES VISUALIZATION
# ==========================================

def make_validation_set(size, seed=SEED + 1):
    """
    Generates a fixed validation set once, with its own seed.
    Every epoch is evaluated on exactly the same images, so the curves are comparable.
    The global random state is restored, so the training stream is not affected.
    """
    rng_state = np.random.get_state()
    np.random.seed(seed)
    inputs, targets = next(data_generator(size))
    np.random.set_state(rng_state)

    x = torch.tensor(inputs['image'], dtype=torch.float32).permute(0, 3, 1, 2).contiguous()
    y_class = torch.tensor(targets['class_out'], dtype=torch.float32)
    y_box = torch.tensor(targets['box_out'], dtype=torch.float32)
    return x, y_class, y_box

@torch.no_grad()
def evaluate(model, x_val, y_val_class, y_val_box, box_weight=1.0, batch_size=128):
    """
    Losses and metrics on the validation set in eval mode
    (BatchNorm uses running statistics, no gradients are computed).
    """
    model.eval()
    sums = defaultdict(float)
    for i in range(0, len(x_val), batch_size):
        x = x_val[i:i + batch_size].to(device)
        y_class = y_val_class[i:i + batch_size].to(device)
        y_box = y_val_box[i:i + batch_size].to(device)
        n = len(x)

        class_logits, box_preds = model(x)
        loss_class = class_criterion(class_logits, y_class).item()
        loss_box = box_criterion(box_preds, y_box).item()

        sums['class_loss'] += loss_class * n
        sums['box_loss'] += loss_box * n
        sums['total_loss'] += (loss_class + box_weight * loss_box) * n
        sums['iou'] += calculate_iou(y_box, box_preds) * n
        sums['acc'] += calculate_accuracy(y_class, class_logits) * n
    model.train()
    return {key: value / len(x_val) for key, value in sums.items()}

# Plot colors: train and validation always keep the same color in every panel
TRAIN_COLOR = '#2a78d6'
VAL_COLOR = '#eb6834'
NEUTRAL_COLOR = '#52514e'
TEXT_COLOR = '#0b0b0b'
MUTED_COLOR = '#898781'
GRID_COLOR = '#e1e0d9'
AXIS_COLOR = '#c3c2b7'

def style_axis(ax, title, xlabel, ylabel, grid_axis='both'):
    """
    Recessive axes and grid, so the data lines carry the visual weight.
    """
    ax.set_title(title, color=TEXT_COLOR, fontsize=11, loc='left')
    ax.set_xlabel(xlabel, color=NEUTRAL_COLOR)
    ax.set_ylabel(ylabel, color=NEUTRAL_COLOR)
    ax.grid(True, axis=grid_axis, color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED_COLOR, labelcolor=NEUTRAL_COLOR)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(AXIS_COLOR)

def plot_history(history, path, title='Training curves'):
    """
    Per-epoch training curves: train vs validation for every loss term,
    IoU and classification accuracy, plus the learning rate schedule.
    """
    epochs_range = np.arange(1, len(history['train_class_loss']) + 1)
    panels = [
        ('Total loss (CE + w * MSE, log scale)', 'total_loss', 'Loss', 'log'),
        ('Classification loss (cross-entropy)', 'class_loss', 'Loss', 'linear'),
        ('Box regression loss (MSE, log scale)', 'box_loss', 'Loss', 'log'),
        ('Box IoU', 'iou', 'IoU', 'linear'),
        ('Classification accuracy', 'acc', 'Accuracy', 'linear'),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (panel_title, key, ylabel, scale) in zip(axes.flat, panels):
        ax.plot(epochs_range, history[f'train_{key}'], color=TRAIN_COLOR, linewidth=2,
                marker='o', markersize=4, label='train (mean over epoch)')
        ax.plot(epochs_range, history[f'val_{key}'], color=VAL_COLOR, linewidth=2,
                marker='o', markersize=4, label='validation (end of epoch)')
        ax.set_yscale(scale)
        if key in ('iou', 'acc'):
            ax.set_ylim(0, 1)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        style_axis(ax, panel_title, 'Epoch', ylabel)
        ax.legend(frameon=False, fontsize=9, labelcolor=NEUTRAL_COLOR)

    ax = axes.flat[5]
    ax.plot(epochs_range, history['lr'], color=NEUTRAL_COLOR, linewidth=2,
            marker='o', markersize=4, drawstyle='steps-post')
    ax.set_yscale('log')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    style_axis(ax, 'Learning rate (StepLR)', 'Epoch', 'LR')

    fig.suptitle(title, color=TEXT_COLOR, fontsize=13)
    fig.tight_layout()
    save_figure(path)

def plot_step_history(step_history, steps_per_epoch, path, window=None):
    """
    Per-step training curves (raw values + moving average).
    Vertical lines mark epoch boundaries.
    """
    window = window or max(16, steps_per_epoch // 8)
    panels = [
        ('Classification loss (cross-entropy)', 'class_loss', 'Loss', 'linear'),
        ('Box regression loss (MSE, log scale)', 'box_loss', 'Loss', 'log'),
        ('Box IoU', 'iou', 'IoU', 'linear'),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (panel_title, key, ylabel, scale) in zip(axes, panels):
        values = np.asarray(step_history[key])
        steps = np.arange(1, len(values) + 1)
        for boundary in range(steps_per_epoch, len(values), steps_per_epoch):
            ax.axvline(boundary, color=AXIS_COLOR, linewidth=1, linestyle='--', zorder=0)
        ax.plot(steps, values, color=TRAIN_COLOR, linewidth=1, alpha=0.35, label='per step')
        if len(values) >= window:
            smoothed = np.convolve(values, np.ones(window) / window, mode='valid')
            ax.plot(steps[window - 1:], smoothed, color=TRAIN_COLOR, linewidth=2,
                    label=f'moving average ({window} steps)')
        ax.set_yscale(scale)
        if key == 'iou':
            ax.set_ylim(0, 1)
        style_axis(ax, panel_title, 'Training step', ylabel, grid_axis='y')
        ax.legend(frameon=False, fontsize=9, labelcolor=NEUTRAL_COLOR)

    fig.suptitle('Training curves per step (vertical lines = epoch boundaries)',
                 color=TEXT_COLOR, fontsize=13)
    fig.tight_layout()
    save_figure(path)

def log_experiment(row, path=MODELS_DIR / 'experiments.csv'):
    """
    Appends one row per training run, so all experiments end up in one table.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with open(path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if write_header:
            writer.writeheader()
        writer.writerow(row)

# ==========================================
#  TEST & CALLBACK ENGINE
# ==========================================

def test_model(model, test_datagen):
    model.eval()
    example, label = next(test_datagen)
    x = example['image']
    y = label['class_out']
    box = label['box_out']

    x_tensor = torch.tensor(x, dtype=torch.float32).permute(0, 3, 1, 2).to(device)

    with torch.no_grad():
        pred_y_logits, pred_box_tensor = model(x_tensor)
        pred_y = F.softmax(pred_y_logits, dim=1).cpu().numpy()
        pred_box = pred_box_tensor.cpu().numpy()

    pred_coords = pred_box[0]
    gt_coords = box[0]
    pred_class = np.argmax(pred_y[0])
    image = x[0]

    gt = emojis[np.argmax(y[0])]['name']
    pred_class_name = emojis[pred_class]['name']

    image = plot_bounding_box(image, gt_coords, pred_coords, norm=True)
    color = 'green' if gt == pred_class_name else 'red'

    plt.imshow(image)
    plt.xlabel(f'Pred: {pred_class_name}', color=color)
    plt.ylabel(f'GT: {gt}', color=color)
    plt.xticks([])
    plt.yticks([])

def test(model, path):
    test_datagen = data_generator(1)
    plt.figure(figsize=(16, 4))
    for i in range(0, 6):
        plt.subplot(1, 6, i + 1)
        test_model(model, test_datagen)
    save_figure(path)

# ==========================================
# PIPELINE TRAINING LOOP
# ==========================================

def parse_args():
    parser = argparse.ArgumentParser(
        description='Train the emoji detector (classification + box localization).')
    parser.add_argument('--run-name', default='baseline',
                        help='experiment name: used for the model file and the figures folder')
    parser.add_argument('--epochs', type=int, default=10,
                        help='maximum number of epochs')
    parser.add_argument('--steps-per-epoch', type=int, default=EPOCH_SIZE,
                        help='training batches per epoch')
    parser.add_argument('--box-weight', type=float, default=1.0,
                        help='w in: total loss = CE + w * MSE (original script: 1.0)')
    parser.add_argument('--patience', type=int, default=3,
                        help='early stopping: epochs without validation IoU improvement')
    parser.add_argument('--seed', type=int, default=SEED)
    return parser.parse_args()

def main():
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    fig_dir = FIG_DIR / args.run_name
    fig_dir.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / f'{args.run_name}.pt'

    plot_dataset_sample(fig_dir / 'dataset_sample.png')

    model = EmojiDetector().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.2)

    print('Evaluating untrained baseline visualization...')
    test(model, fig_dir / 'predictions_untrained.png')

    train_gen = data_generator(batch_size=BATCH_SIZE)
    epochs = args.epochs
    steps_per_epoch = args.steps_per_epoch

    best_iou = -1.0
    best_epoch = 0
    best_val = {}
    patience = args.patience
    patience_counter = 0

    # Fixed validation set and containers for the training curves
    x_val, y_val_class, y_val_box = make_validation_set(VAL_SIZE)
    history = defaultdict(list)       # one value per epoch
    step_history = defaultdict(list)  # one value per training step

    print(f"\nStarting the network training execution pipeline... (run: {args.run_name})")
    start_time = time.time()

    for epoch in range(epochs):
        model.train()
        epoch_class_loss = 0.0
        epoch_box_loss = 0.0
        epoch_iou = 0.0
        epoch_acc = 0.0

        for step in range(steps_per_epoch):
            inputs, targets = next(train_gen)

            # Transpose shapes from (B, H, W, C) to PyTorch layout requirement (B, C, H, W)
            x_train = torch.tensor(inputs['image'], dtype=torch.float32).permute(0, 3, 1, 2).to(device)
            y_class = torch.tensor(targets['class_out'], dtype=torch.float32).to(device)
            y_box = torch.tensor(targets['box_out'], dtype=torch.float32).to(device)

            optimizer.zero_grad()

            # Forward pass and loss tracking
            class_logits, box_preds = model(x_train)
            loss_class = class_criterion(class_logits, y_class)
            loss_box = box_criterion(box_preds, y_box)
            total_loss = loss_class + args.box_weight * loss_box

            # Optimization step
            total_loss.backward()
            optimizer.step()

            # Accumulate metrics (detach: metrics must not be part of the autograd graph)
            step_iou = calculate_iou(y_box, box_preds.detach())
            step_acc = calculate_accuracy(y_class, class_logits.detach())
            epoch_class_loss += loss_class.item()
            epoch_box_loss += loss_box.item()
            epoch_iou += step_iou
            epoch_acc += step_acc

            step_history['class_loss'].append(loss_class.item())
            step_history['box_loss'].append(loss_box.item())
            step_history['iou'].append(step_iou)

        avg_class_loss = epoch_class_loss / steps_per_epoch
        avg_box_loss = epoch_box_loss / steps_per_epoch
        avg_iou = epoch_iou / steps_per_epoch
        avg_acc = epoch_acc / steps_per_epoch

        # Track parameter metrics
        current_lr = optimizer.param_groups[0]['lr']
        val = evaluate(model, x_val, y_val_class, y_val_box, box_weight=args.box_weight)

        history['train_class_loss'].append(avg_class_loss)
        history['train_box_loss'].append(avg_box_loss)
        history['train_total_loss'].append(avg_class_loss + args.box_weight * avg_box_loss)
        history['train_iou'].append(avg_iou)
        history['train_acc'].append(avg_acc)
        for key, value in val.items():
            history[f'val_{key}'].append(value)
        history['lr'].append(current_lr)

        print(f"Epoch {epoch+1}/{epochs} -> Class Loss: {avg_class_loss:.4f} | Box MSE Loss: {avg_box_loss:.4f} | Box IoU: {avg_iou:.4f} | Acc: {avg_acc:.3f} | LR: {current_lr:.7f}")
        print(f"{'':>11}Val -> Class Loss: {val['class_loss']:.4f} | Box MSE Loss: {val['box_loss']:.4f} | Box IoU: {val['iou']:.4f} | Acc: {val['acc']:.3f}")

        # Save performance samples at the end of each training loop epoch
        test(model, fig_dir / f'predictions_epoch_{epoch + 1:02d}.png')

        # Learning rate adjustments
        scheduler.step()
        for param_group in optimizer.param_groups:
            param_group['lr'] = max(param_group['lr'], 3e-7)

        # Early stopping and best-model checkpoint, both based on validation IoU
        if val['iou'] > best_iou:
            best_iou = val['iou']
            best_epoch = epoch + 1
            best_val = val
            patience_counter = 0
            save_model(model, model_path, epoch=best_epoch, val_metrics=val, config=vars(args))
            print(f"{'':>11}New best val IoU -> model saved to {model_path.relative_to(BASE_DIR)}")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping triggered at epoch {epoch+1}. Best val IoU: {best_iou:.4f} (epoch {best_epoch})")
                break

    train_time = time.time() - start_time

    # ==========================================
    # TRAINING CURVES & EXPERIMENT LOG
    # ==========================================

    title = (f'Training curves: {args.run_name} (w = {args.box_weight}, '
             f'{steps_per_epoch} steps/epoch, seed = {args.seed})')
    plot_history(history, fig_dir / 'training_curves.png', title=title)
    plot_step_history(step_history, steps_per_epoch, fig_dir / 'training_curves_steps.png')

    log_experiment({
        'run_name': args.run_name,
        'box_weight': args.box_weight,
        'steps_per_epoch': steps_per_epoch,
        'epochs_run': len(history['val_iou']),
        'best_epoch': best_epoch,
        'best_val_iou': round(best_iou, 4),
        'val_acc_at_best': round(best_val['acc'], 4),
        'last_val_iou': round(history['val_iou'][-1], 4),
        'last_val_acc': round(history['val_acc'][-1], 4),
        'train_time_s': round(train_time, 1),
        'device': str(device),
    })

    print(f"\nTraining time: {train_time:.1f} s")
    print(f"Best model (epoch {best_epoch}, val IoU {best_iou:.4f}, val acc {best_val['acc']:.3f}): {model_path}")
    print(f"Figures: {fig_dir}")


if __name__ == '__main__':
    main()
