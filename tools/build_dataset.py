#!/usr/bin/env python3
"""Assemble a YOLO-format detection dataset from labeled CatCam frames.

Reads every frame in ``--frames`` that has a reviewed label file in
``--labels`` (``<stem>.txt``; an empty file is a valid "no cats" negative)
and copies images + labels into::

    data/training/dataset/
        images/train/*.jpg   images/val/*.jpg
        labels/train/*.txt   labels/val/*.txt
        data.yaml

Class 0 = cat. Split is deterministic (seeded shuffle).
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frames", default="data/training/frames")
    ap.add_argument("--labels", default="data/training/labels")
    ap.add_argument("--out", default="data/training/dataset")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="catcam")
    args = ap.parse_args()

    frames = Path(args.frames).resolve()
    labels = Path(args.labels).resolve()
    out = Path(args.out).resolve()

    pairs: list[tuple[Path, Path]] = []
    for img in sorted(frames.glob("*.jpg")):
        lab = labels / (img.stem + ".txt")
        if lab.exists():
            pairs.append((img, lab))
    if len(pairs) < 2:
        print(f"need at least 2 labeled frames, found {len(pairs)}")
        return 1

    rng = random.Random(args.seed)
    rng.shuffle(pairs)
    n_val = max(1, int(round(len(pairs) * args.val_frac)))
    splits = {"val": pairs[:n_val], "train": pairs[n_val:]}

    for sub in ("images", "labels"):
        for split in splits:
            d = out / sub / split
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True)

    boxes_total = 0
    negatives = 0
    for split, items in splits.items():
        for img, lab in items:
            shutil.copy2(img, out / "images" / split / img.name)
            shutil.copy2(lab, out / "labels" / split / lab.name)
            lines = [ln for ln in lab.read_text().splitlines() if ln.strip()]
            if lines:
                boxes_total += len(lines)
            else:
                negatives += 1

    yaml_path = out / "data.yaml"
    yaml_path.write_text(
        f"path: {out}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n  0: cat\n"
    )
    print(
        f"dataset {out}: train={len(splits['train'])} val={len(splits['val'])} "
        f"boxes={boxes_total} negatives={negatives}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
