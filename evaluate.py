"""Measure a binary Sentinel U-Net checkpoint on deterministic center crops."""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from dataset import OilSpillDataset


def counts(truth, pred):
    """Return TP, FP, FN, TN for binary masks."""
    truth, pred = np.asarray(truth, bool), np.asarray(pred, bool)
    if truth.shape != pred.shape:
        raise ValueError("Mask shapes differ")
    tp = int(np.count_nonzero(truth & pred))
    fp = int(np.count_nonzero(pred)) - tp
    fn = int(np.count_nonzero(truth)) - tp
    return tp, fp, fn, truth.size - tp - fp - fn


def pixel_metrics(tp, fp, fn, tn):
    union = tp + fp + fn
    return dict(iou=tp / union if union else 1.0,
                dice=2 * tp / (tp + union) if union else 1.0,
                precision=tp / (tp + fp) if tp + fp else 0.0,
                recall=tp / (tp + fn) if tp + fn else 0.0,
                accuracy=(tp + tn) / (union + tn))


def detection_metrics(rows, min_area):
    actual = [tp + fn > 0 for tp, fp, fn, tn in rows]
    predicted = [tp + fp > min_area for tp, fp, fn, tn in rows]
    tp, fp, fn, tn = counts(actual, predicted)
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, clean=fp + tn,
                precision=tp / (tp + fp) if tp + fp else None,
                recall=tp / (tp + fn) if tp + fn else None,
                false_alarm_rate=fp / (fp + tn) if fp + tn else None)


def summarize(rows, area):
    pooled = pixel_metrics(*map(sum, zip(*rows)))
    individual = [pixel_metrics(*row) for row in rows]
    means = {k: sum(m[k] for m in individual) / len(rows) for k in pooled}
    return dict(pooled=pooled, per_image_mean=means,
                detection=detection_metrics(rows, area))


def grayscale(image):
    import cv2
    return cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)


def otsu(image):
    import cv2
    _, dark = cv2.threshold(grayscale(image), 0, 255,
                            cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    return cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0


def validation_set(args):
    if args.val_image_dir:
        images, masks = args.val_image_dir, args.val_mask_dir
    else:
        # Project layout: dataset/{test,train}/sentinel/{image,label}
        test = args.image_dir.resolve()
        train = test.parents[2] / "train" / test.parent.name
        images, masks = train / test.name, train / args.mask_dir.resolve().name
    if images.samefile(args.image_dir) or masks.samefile(args.mask_dir):
        raise ValueError("Validation and test folders must be separate")
    data = OilSpillDataset(images, masks, deterministic=True)
    if not data:
        raise ValueError(f"No validation images in {images}")
    if args.val_image_dir:
        return data, f"Provided validation set ({images})"
    indices = random.Random(42).sample(range(len(data)), max(1, len(data) // 10))
    return Subset(data, indices), (
        f"10% training sample, seed 42 ({images}). May overlap model training "
        "because local_train.py used an unseeded split.")


def predictions(model, data, device, batch):
    for x, y in DataLoader(data, batch_size=batch, shuffle=False):
        probs = model(x.to(device)).sigmoid()[:, 0].cpu().numpy()
        yield from zip(x[:, 0].numpy(), y[:, 0].numpy().astype(bool), probs)


def select_threshold(model, validation, device, batch):
    totals = {i / 100: np.zeros(4, dtype=np.int64) for i in range(10, 91, 5)}
    for _, truth, prob in predictions(model, validation, device, batch):
        for t in totals:
            totals[t] += counts(truth, prob >= t)
    scores = {t: pixel_metrics(*map(int, row))["dice"] for t, row in totals.items()}
    best = max(scores, key=lambda t: (scores[t], -abs(round(t * 100) - 50)))
    return best, scores


@torch.no_grad()
def benchmark(model, sample, device, weights):
    x = sample.unsqueeze(0).to(device)
    for _ in range(5):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    times = []
    for _ in range(100):
        start = time.perf_counter()
        model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
    name = "cuda " + torch.cuda.get_device_name() if device.type == "cuda" else "cpu"
    return dict(device=name, parameters=sum(p.numel() for p in model.parameters()),
                weights_MB=weights.stat().st_size / 1e6, input_shape=list(x.shape),
                warmups=5, runs=100, mean_ms=float(np.mean(times)),
                p95_ms=float(np.percentile(times, 95)))


def save_examples(folder, data, rows, packed, area):
    import cv2
    folder.mkdir(parents=True, exist_ok=True)
    scores = [pixel_metrics(*r)["iou"] for r in rows]
    ranked = sorted(range(len(rows)), key=scores.__getitem__)
    alarms = [i for i in ranked if rows[i][0] + rows[i][2] == 0 and rows[i][1] > area]
    # Prefer distinct cases, keeping the actual top and bottom rankings.
    extremes = set(ranked[:3] + ranked[-3:])
    alarms.sort(key=lambda i: (i in extremes, -rows[i][1]))
    saved = []
    for group, indices in [("best", ranked[::-1][:3]), ("worst", ranked[:3]),
                           ("false_alarm", alarms[:2])]:
        for rank in range(1, (2 if group == "false_alarm" else 3) + 1):
            path = folder / f"{group}_{rank}.png"
            if rank > len(indices):
                path.unlink(missing_ok=True)  # Avoid stale examples on reruns.
                continue
            i = indices[rank - 1]
            x, y = data[i]
            base = cv2.cvtColor(grayscale(x[0].numpy()), cv2.COLOR_GRAY2BGR)
            truth = y[0].numpy().astype(bool)
            pred = np.unpackbits(packed[i], count=truth.size).reshape(truth.shape).astype(bool)
            panels = []
            for label, mask, color in [("Input", None, None), ("Ground truth", truth, (0, 255, 0)),
                                       ("Prediction", pred, (0, 80, 255))]:
                panel = base.copy()
                if mask is not None:
                    panel[mask] = 0.45 * panel[mask] + 0.55 * np.array(color)
                panel = cv2.copyMakeBorder(panel, 26, 0, 0, 0, cv2.BORDER_CONSTANT)
                cv2.putText(panel, label, (5, 18), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (255, 255, 255), 1, cv2.LINE_AA)
                panels.append(panel)
            if not cv2.imwrite(str(path), np.hstack(panels)):
                raise OSError(path)
            saved.append(dict(file=path.name, source=data.filenames[i], iou=scores[i]))
    return saved


def report(out, results):
    lines = ["# Oil-spill evaluation", ""]

    def table(title, rows):
        keys = list(rows[0])
        lines.extend([f"## {title}", "", "| " + " | ".join(keys) + " |",
                      "|" + "---|" * len(keys)])
        for row in rows:
            values = ["N/A" if v is None else f"{v:.6f}" if isinstance(v, float)
                      else str(v) for v in row.values()]
            lines.append("| " + " | ".join(values) + " |")
        lines.append("")

    lines.extend([results["validation_source"], results["conventions"], ""])
    table("Validation sweep", [dict(threshold=t, pooled_dice=d)
                               for t, d in results["validation_dice"].items()])
    table("Test set", [results["test_info"]])
    methods = results["methods"]
    table("Test pixel metrics", [dict(method=name, averaging=avg, **metrics[avg])
                                 for name, metrics in methods.items()
                                 for avg in ("pooled", "per_image_mean")])
    table("Test patch detection", [dict(method=name, **m["detection"])
                                   for name, m in methods.items()])
    table("Model size and forward latency", [results["benchmark"]])
    table("Selected U-Net examples", results["examples"])
    lines.append(results["example_note"])
    markdown = "\n".join(lines) + "\n"
    (out / "results.md").write_text(markdown, encoding="utf-8")
    (out / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False),
                                      encoding="utf-8")
    print(markdown)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--mask-dir", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=Path("best_unet.pth"))
    parser.add_argument("--val-image-dir", type=Path)
    parser.add_argument("--val-mask-dir", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--min-area-px", type=int, default=100)
    parser.add_argument("--out-dir", type=Path, default=Path("eval_results"))
    args = parser.parse_args()
    if bool(args.val_image_dir) != bool(args.val_mask_dir):
        parser.error("Supply both validation directories or neither")
    if args.batch_size < 1 or args.min_area_px < 0:
        parser.error("Batch size must be positive and minimum area nonnegative")

    import segmentation_models_pytorch as smp
    validation, source = validation_set(args)
    test = OilSpillDataset(args.image_dir, args.mask_dir, deterministic=True)
    if not test:
        parser.error("No test images found")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = smp.Unet(encoder_name="resnet18", encoder_weights=None, in_channels=1, classes=1)
    model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    model.to(device).eval()
    chosen, sweep = select_threshold(model, validation, device, args.batch_size)

    fixed, selected, baseline, packed = [], [], [], []
    for image, truth, prob in predictions(model, test, device, args.batch_size):
        mask = prob >= chosen
        fixed.append(counts(truth, prob >= 0.5))
        selected.append(counts(truth, mask))
        baseline.append(counts(truth, otsu(image)))
        packed.append(np.packbits(mask))

    area = args.min_area_px
    examples = save_examples(args.out_dir / "examples", test, selected, packed, area)
    results = dict(
        validation_source=f"{source} Validation patches: {len(validation)}.",
        validation_dice=sweep,
        conventions="Center crops. Highest pooled validation Dice wins, ties favor proximity "
                    "to 0.5. Both masks empty gives IoU and Dice 1. Undefined pixel precision "
                    "or recall scores 0. Undefined patch rates are N/A. Any true oil pixel "
                    "marks a spill. Predicted area must strictly exceed min_area_px.",
        test_info=dict(patches=len(test), empty_ground_truth=sum(tp + fn == 0
                       for tp, fp, fn, tn in fixed), min_area_px=area, chosen_threshold=chosen),
        methods={"U-Net fixed 0.50": summarize(fixed, area),
                 f"U-Net selected {chosen:.2f}": summarize(selected, area),
                 "Dark Otsu + 3x3 opening": summarize(baseline, area)},
        benchmark=benchmark(model, test[0][0], device, args.weights),
        examples=examples,
        example_note=f"Saved {len(examples)}/8 panels. Only available cases are included. "
                     "A patch can qualify for multiple categories.")
    report(args.out_dir, results)


if __name__ == "__main__":
    main()

