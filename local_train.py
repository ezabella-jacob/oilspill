import argparse
import json
import logging
import random
from pathlib import Path

import numpy as np
import segmentation_models_pytorch as smp
import torch
from torch.utils.data import DataLoader, Subset

from dataset import OilSpillDataset


def main():
    parser = argparse.ArgumentParser()
    default = Path.home() / "Downloads" / "dataset" / "train" / "sentinel"
    parser.add_argument("--image-dir", type=Path, default=default / "image")
    parser.add_argument("--mask-dir", type=Path, default=default / "label")
    parser.add_argument("--checkpoint", type=Path, default=Path("best_unet.pth"))
    parser.add_argument("--split-file", type=Path, default=Path("split.json"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train = OilSpillDataset(args.image_dir, args.mask_dir, augment=True)
    val = OilSpillDataset(args.image_dir, args.mask_dir, deterministic=True)
    if len(train) < 2:
        parser.error("Need at least two images for a train/validation split")
    # Match evaluate.py's training-folder fallback for seed 42.
    val_ids = random.Random(args.seed).sample(range(len(train)), max(1, len(train) // 10))
    held_out = set(val_ids)
    train_ids = [i for i in range(len(train)) if i not in held_out]
    split = {"seed": args.seed, "train": [train.filenames[i] for i in train_ids],
             "validation": [val.filenames[i] for i in val_ids]}
    args.split_file.parent.mkdir(parents=True, exist_ok=True)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    args.split_file.write_text(json.dumps(split, indent=2), encoding="utf-8")
    train_loader = DataLoader(Subset(train, train_ids), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(Subset(val, val_ids), batch_size=args.batch_size)

    model = smp.Unet(encoder_name="resnet18", encoder_weights="imagenet",
                     in_channels=1, classes=1).to(device)
    dice_loss = smp.losses.DiceLoss(mode="binary")
    bce = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    def combined_loss(pred, target):
        return dice_loss(pred, target) + bce(pred, target)

    best_dice = -1.0
    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        for images, masks in train_loader:
            optimizer.zero_grad()
            loss = combined_loss(model(images.to(device)), masks.to(device))
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(images)

        model.eval()
        val_loss = 0.0
        tp = fp = fn = 0
        with torch.no_grad():
            for images, masks in val_loader:
                logits = model(images.to(device))
                masks = masks.to(device)
                val_loss += combined_loss(logits, masks).item() * len(images)
                pred, truth = logits >= 0, masks.bool()
                tp += (pred & truth).sum().item()
                fp += (pred & ~truth).sum().item()
                fn += (~pred & truth).sum().item()
        union = tp + fp + fn
        iou = tp / union if union else 1.0
        dice = 2 * tp / (tp + union) if union else 1.0
        logging.info("Epoch %d/%d train_loss=%.5f val_loss=%.5f val_iou=%.5f val_dice=%.5f",
                     epoch + 1, args.epochs, train_loss / len(train_ids),
                     val_loss / len(val_ids), iou, dice)
        if dice > best_dice:
            torch.save(model.state_dict(), args.checkpoint)
            best_dice = dice
            logging.info("Saved best validation Dice checkpoint to %s", args.checkpoint)


if __name__ == "__main__":
    main()
