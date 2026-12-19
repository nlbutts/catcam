#!/usr/bin/env python3
"""Turn raw Grounding DINO prelabels into cleaned boxes for the labeler.

Input (``data/training/prelabels_raw.json``)::

    filename -> {"boxes": [[x1,y1,x2,y2], ...], "scores": [0.81, ...]}

or the legacy ``filename -> [[x1,y1,x2,y2], ...]`` shape.

Cleaning steps per frame:
* drop boxes smaller than ``--min-side`` px,
* drop boxes covering more than ``--max-area-frac`` of the frame
  (Grounding DINO false positives on the mesh/ramp),
* drop boxes below ``--min-score`` (when scores are available),
* merge near-duplicate overlapping boxes (IoU >= ``--iou``), keeping the
  highest-scoring box of each cluster,
* cap at ``--max-boxes``.

Output (``data/training/prelabels.json``): ``filename -> [[x1,y1,x2,y2], ...]``
as consumed by ``tools/labeler.py --prelabels``.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from PIL import Image


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, x2 - x1), max(0.0, y2 - y1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-9)


def nms(boxes: list[list[float]], scores: list[float], iou_thresh: float):
    """Greedy NMS: sort by score desc, keep box if IoU with kept boxes < thresh."""
    order = sorted(range(len(boxes)), key=lambda i: scores[i], reverse=True)
    kept_idx: list[int] = []
    for i in order:
        if all(iou(boxes[i], boxes[j]) < iou_thresh for j in kept_idx):
            kept_idx.append(i)
    return [boxes[i] for i in kept_idx], [scores[i] for i in kept_idx]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--prelabels", default="data/training/prelabels_raw.json")
    ap.add_argument("--out", default="data/training/prelabels.json")
    ap.add_argument("--frames", default="data/training/frames")
    ap.add_argument("--iou", type=float, default=0.35)
    ap.add_argument("--max-area-frac", type=float, default=0.08)
    ap.add_argument("--min-score", type=float, default=0.0)
    ap.add_argument("--min-side", type=float, default=8.0)
    ap.add_argument("--max-boxes", type=int, default=4)
    args = ap.parse_args()

    raw = json.loads(Path(args.prelabels).read_text())
    sizes: dict[str, tuple[int, int]] = {}
    cleaned: dict[str, list] = {}
    dropped = merged = 0
    for name, entry in raw.items():
        if isinstance(entry, dict):
            boxes = [[float(v) for v in b] for b in entry.get("boxes", [])]
            scores = [float(s) for s in entry.get("scores", [1.0] * len(boxes))]
        else:
            boxes = [[float(v) for v in b] for b in entry]
            scores = [1.0] * len(boxes)

        fp = Path(args.frames) / name
        if name not in sizes:
            try:
                with Image.open(fp) as im:
                    sizes[name] = im.size
            except Exception:
                cleaned[name] = []
                continue
        w, h = sizes[name]
        frame_area = float(w * h)

        keep_boxes, keep_scores = [], []
        for b, s in zip(boxes, scores):
            if s < args.min_score:
                dropped += 1
                continue
            if (b[2] - b[0]) < args.min_side or (b[3] - b[1]) < args.min_side:
                dropped += 1
                continue
            area = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
            if area / frame_area > args.max_area_frac:
                dropped += 1
                continue
            keep_boxes.append(b)
            keep_scores.append(s)

        before = len(keep_boxes)
        keep_boxes, keep_scores = nms(keep_boxes, keep_scores, args.iou)
        merged += before - len(keep_boxes)
        # highest score first, capped
        cleaned[name] = keep_boxes[: args.max_boxes]

    Path(args.out).write_text(json.dumps(cleaned))
    print(f"cleaned {len(cleaned)} frames: dropped {dropped}, merged {merged} duplicates")
    print("box-count distribution:", dict(Counter(len(v) for v in cleaned.values())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
