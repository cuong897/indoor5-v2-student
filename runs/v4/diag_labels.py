"""What the augmentation pipeline does to the LABELS, measured on CPU.

The 100-epoch resnet50 run peaked at epoch 10 and fell for the next 90 while
train_loss kept dropping. A loss that falls faster than the baseline's under
*stronger* augmentation is backwards - unless the pipeline is quietly deleting
the hard labels. This measures that directly, without training anything.

Run:  python runs/v4/diag_labels.py --n 400
"""
import argparse
import os
import random
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import utils.dataset as ds_mod
from utils.dataset import DetectionDataset
from utils.misc import CLASSES


class CountingPipeline:
    """Wraps an A.Compose and records boxes in vs boxes out."""

    def __init__(self, inner):
        self.inner = inner
        self.boxes_in = 0
        self.boxes_out = 0

    def __call__(self, **kw):
        self.boxes_in += len(kw.get("bboxes", []))
        out = self.inner(**kw)
        self.boxes_out += len(out["bboxes"])
        return out


def instrument(dataset):
    """Count boxes killed by box_candidates (mosaic clipping) and by the
    albumentations pipeline (min_visibility / min_area / cutout)."""
    stats = {"mosaic_in": 0, "mosaic_kept": 0}
    real_bc = ds_mod.box_candidates

    def counting_bc(before, after, **kw):
        keep = real_bc(before, after, **kw)
        stats["mosaic_in"] += len(keep)
        stats["mosaic_kept"] += int(keep.sum())
        return keep

    ds_mod.box_candidates = counting_bc
    dataset.transforms = CountingPipeline(dataset.transforms)
    if dataset.mosaic_transforms is not None:
        dataset.mosaic_transforms = CountingPipeline(dataset.mosaic_transforms)
    return stats, real_bc


def sweep(name, mosaic_prob, args):
    random.seed(args.seed)
    np.random.seed(args.seed)

    dataset = DetectionDataset(args.train_data, args.image_dir, img_size=args.img_size,
                               is_train=True, mosaic_prob=mosaic_prob,
                               resize_mode="letterbox")
    stats, real_bc = instrument(dataset)

    indices = list(range(len(dataset)))
    random.shuffle(indices)
    indices = indices[:args.n]

    # ground truth actually present on those source images, before any augmentation
    gt_boxes = sum(len(dataset.annotations[dataset.images[i]["id"]]) for i in indices)

    per_sample, sides, per_class = [], [], Counter()
    empties = 0
    for i in indices:
        _, target = dataset[i]
        b = target["boxes"].numpy()
        per_sample.append(len(b))
        if len(b) == 0:
            empties += 1
        else:
            sides.extend(np.sqrt((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])).tolist())
        for lab in target["labels"].tolist():
            per_class[CLASSES[lab]] += 1

    ds_mod.box_candidates = real_bc

    pipe = dataset.mosaic_transforms if mosaic_prob >= 1.0 else dataset.transforms
    sides = np.asarray(sides) if sides else np.zeros(1)

    print("\n===== %s  (mosaic_prob=%s, n=%d samples) =====" % (name, mosaic_prob, args.n))
    print("  GT boxes on the %d source images      : %d" % (args.n, gt_boxes))
    print("  labels handed to the loss                   : %d   (%.2fx source)"
          % (sum(per_sample), sum(per_sample) / max(gt_boxes, 1)))
    print("  labels per sample  mean %.2f  median %.0f  max %d"
          % (np.mean(per_sample), np.median(per_sample), max(per_sample)))
    print("  samples with ZERO labels                    : %d (%.1f%%)"
          % (empties, 100.0 * empties / args.n))
    if stats["mosaic_in"]:
        killed = stats["mosaic_in"] - stats["mosaic_kept"]
        print("  box_candidates (mosaic clipping)            : %d/%d kept, %d dropped (%.1f%%)"
              % (stats["mosaic_kept"], stats["mosaic_in"], killed,
                 100.0 * killed / stats["mosaic_in"]))
    if isinstance(pipe, CountingPipeline) and pipe.boxes_in:
        killed = pipe.boxes_in - pipe.boxes_out
        print("  albumentations (min_vis/min_area/cutout)    : %d/%d kept, %d dropped (%.1f%%)"
              % (pipe.boxes_out, pipe.boxes_in, killed, 100.0 * killed / pipe.boxes_in))
    print("  box size in network px (sqrt of area)")
    print("      p10 %6.1f   median %6.1f   p90 %6.1f"
          % (np.percentile(sides, 10), np.median(sides), np.percentile(sides, 90)))
    print("      under 32px (COCO small)                 : %.1f%%" % (100.0 * (sides < 32).mean()))
    print("  per class: " + "  ".join("%s:%d" % (c, per_class[c]) for c in CLASSES))
    return {"labels": sum(per_sample), "gt": gt_boxes, "sides": sides,
            "empties": empties, "per_class": per_class}


def cutout_probe(args):
    """Does albumentations 2.0.8 CoarseDropout remove a box it fully covers?

    This is the probe that justified replacing it. `utils.augmentations.cutout` is
    now a hand-written numpy version that drops the label of any box erased past
    `max_erased`; `runs/v4/test_cutout.py` pins that behaviour down.
    """
    import albumentations as A
    from utils.augmentations import cutout, BBOX_PARAMS

    img = np.full((200, 200, 3), 40, dtype=np.uint8)
    box = [80.0, 80.0, 120.0, 120.0]        # 40x40 object dead centre
    hole = A.Compose(
        [A.CoarseDropout(num_holes_range=(1, 1),
                         hole_height_range=(1.0, 1.0), hole_width_range=(1.0, 1.0),
                         fill=114, p=1.0)],
        bbox_params=A.BboxParams(min_visibility=0.25, min_area=16, **BBOX_PARAMS))
    out = hole(image=img, bboxes=[box], class_labels=[0])
    print("\n===== cutout probe =====")
    print("  albumentations %s" % A.__version__)
    print("  hole covering 100%% of the frame -> boxes left: %d" % len(out["bboxes"]))
    if len(out["bboxes"]):
        print("  => CoarseDropout is NOT bbox-aware: an object erased to grey keeps")
        print("     its full label. Every hole that swallows an object is label noise.")
    else:
        print("  => CoarseDropout drops fully-occluded boxes by itself.")

    # How often does the hole SIZE that was in use actually swallow a whole box?
    # If the answer is ~0 then cutout was never the thing that cost 0.086 mAP,
    # whatever its bbox handling was.
    swallowed, dropped, total = 0, 0, 0
    rng = np.random.default_rng(args.seed)
    for _ in range(1000):
        side = float(rng.integers(20, 90))          # object side in a 640 frame
        cx, cy = rng.integers(100, 540, size=2).astype(float)
        b = [cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2]
        frame = np.full((640, 640, 3), 40, dtype=np.uint8)
        img, boxes, _ = cutout(frame, [b], [0], prob=0.3, rng=rng)
        total += 1
        x1, y1, x2, y2 = (int(v) for v in b)
        patch = img[y1:y2, x1:x2]
        if patch.size and (patch == 114).all(axis=2).mean() > 0.6:
            swallowed += 1
            dropped += (len(boxes) == 0)
    print("  hole size in use erases >60%% of an object in %d/%d draws (%.2f%%)"
          % (swallowed, total, 100.0 * swallowed / total))
    print("  of those, the rewritten cutout dropped the stale label: %d/%d"
          % (dropped, swallowed))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train_data", default="./public/annotations/train.json")
    p.add_argument("--image_dir", default="./public/train/images")
    p.add_argument("--img_size", type=int, default=640)
    p.add_argument("--n", type=int, default=400)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--probs", default="0.0,0.5,1.0",
                   help="mosaic_prob values to sweep. 0.0 is the test-time reference, "
                        "0.5 the shipped recipe, 1.0 the one that lost 0.086 mAP")
    p.add_argument("--no_cutout_probe", action="store_true")
    args = p.parse_args()

    labels = {0.0: "NO MOSAIC  (what test time looks like)",
              0.5: "mosaic_prob 0.5  (the SHIPPED recipe)",
              1.0: "mosaic_prob 1.0  (the FAILED recipe)"}
    results = []
    for prob in [float(v) for v in args.probs.split(",")]:
        results.append((prob, sweep(labels.get(prob, "mosaic_prob %g" % prob), prob, args)))

    print("\n===== verdict =====")
    for prob, r in results:
        print("  mosaic %-6g labels/sample %6.2f   median box %6.1fpx   "
              "small(<32px) %5.1f%%   empty %5.1f%%"
              % (prob, r["labels"] / args.n, np.median(r["sides"]),
                 100.0 * (r["sides"] < 32).mean(), 100.0 * r["empties"] / args.n))

    if not args.no_cutout_probe:
        cutout_probe(args)


if __name__ == "__main__":
    main()
