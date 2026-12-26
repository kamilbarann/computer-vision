# -*- coding: utf-8 -*-
"""
Object localization on the test set (emojis/test) with a trained EmojiDetector.

Every test emoji is pasted at random positions on a 144x144 white canvas,
exactly like the training examples, so the ground-truth box is known and
the predicted box can be scored with IoU.

Usage (from the lab02 folder):
    uv run python Object_Localization_test.py --model models/long.pt
"""

import argparse
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import torch

from Object_Localization_with_pytorch import (
    BASE_DIR, FIG_DIR, device, emojis, load_model, plot_bounding_box, calculate_iou, save_figure)

TEST_DIR = BASE_DIR / 'emojis' / 'test'
TRAIN_FILES = {values['file'] for values in emojis.values()}


def load_emoji(path):
    """
    Same preprocessing as in training: RGBA PNG -> RGB on a solid white background.
    """
    png_file = Image.open(path).convert('RGBA')
    rgb = Image.new('RGB', png_file.size, (255, 255, 255))
    rgb.paste(png_file, mask=png_file.split()[3])
    return np.array(rgb)


def place_on_canvas(emoji_rgb, rng):
    """
    Pastes the 72x72 emoji at a random position of a 144x144 white canvas,
    like create_example() in the training script.
    Returns the image scaled to [0, 1] and the ground-truth box (row, col),
    normalized with the same rule as in training.
    """
    image = np.ones((144, 144, 3), dtype=np.uint8) * 255
    row, col = rng.integers(0, 72, size=2)
    image[row:row + 72, col:col + 72, :] = emoji_rgb
    return image / 255.0, np.array([(row + 10) / 144, (col + 10) / 144])


@torch.no_grad()
def localize(model, images):
    """
    Runs the model on a batch of (144, 144, 3) images.
    Returns predicted boxes (N, 2) and predicted class ids (N,).
    """
    x = torch.tensor(np.stack(images), dtype=torch.float32).permute(0, 3, 1, 2).to(device)
    class_logits, boxes = model(x)
    return boxes.cpu(), class_logits.argmax(dim=1).cpu()


def parse_args():
    parser = argparse.ArgumentParser(description='Localize test-set emojis with a trained model.')
    parser.add_argument('--model', default='models/long.pt',
                        help='checkpoint saved by Object_Localization_with_pytorch.py')
    parser.add_argument('--samples', type=int, default=100,
                        help='random placements of every test emoji')
    parser.add_argument('--seed', type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    model, checkpoint = load_model(BASE_DIR / args.model)
    model.to(device)
    class_names = checkpoint['class_names']
    print(f"Model: {args.model} (epoch {checkpoint['epoch']}, "
          f"val IoU {checkpoint['val_metrics']['iou']:.4f}, val acc {checkpoint['val_metrics']['acc']:.3f})")

    test_files = sorted(TEST_DIR.glob('*.png'))
    out_dir = FIG_DIR / 'test'
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'Test emoji':<12}{'In training':<13}{'Mean IoU':>9}{'IoU > 0.5':>11}   Most frequent predicted class")
    fig, axes = plt.subplots(2, 3, figsize=(12, 9), layout='constrained')
    all_ious = []
    for ax, path in zip(axes.flat, test_files):
        emoji_rgb = load_emoji(path)
        samples = [place_on_canvas(emoji_rgb, rng) for _ in range(args.samples)]
        images = [image for image, _ in samples]
        gt_boxes = torch.tensor(np.stack([box for _, box in samples]), dtype=torch.float32)

        pred_boxes, pred_classes = localize(model, images)
        ious = np.array([calculate_iou(gt_boxes[i:i + 1], pred_boxes[i:i + 1]) for i in range(len(images))])
        all_ious.extend(ious)

        seen = path.name in TRAIN_FILES
        top_class, top_count = Counter(pred_classes.tolist()).most_common(1)[0]
        print(f"{path.stem:<12}{('yes' if seen else 'no'):<13}{ious.mean():>9.3f}{(ious > 0.5).mean():>11.0%}"
              f"   {class_names[top_class]} ({top_count}/{len(images)})")

        # One placement per emoji: ground-truth box (green) vs predicted box (red)
        image = plot_bounding_box(images[0], gt_boxes[0].numpy(), pred_boxes[0].numpy(), norm=True)
        ax.imshow(image)
        ax.set_title(f"{path.stem} ({'seen' if seen else 'unseen'} in training)\n"
                     f"IoU = {ious[0]:.2f} | predicted class: {class_names[pred_classes[0]]}", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])

    all_ious = np.array(all_ious)
    print(f"\nWhole test set ({len(all_ious)} placements): mean IoU = {all_ious.mean():.3f}, "
          f"IoU > 0.5 for {(all_ious > 0.5).mean():.0%}")

    fig.suptitle(f'Localization on the test set (green = ground truth, red = prediction), model: {args.model}')
    save_figure(out_dir / 'test_predictions.png')
    print(f"Figure: {out_dir / 'test_predictions.png'}")


if __name__ == '__main__':
    main()
