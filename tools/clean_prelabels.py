#!/usr/bin/env python3
"""Clean up Grounding DINO prelabels before human review.

* drops absurdly large boxes (more than ``--max-area-frac`` of the frame —
  those are false positives on the mesh/ramp), and
* merges near-duplicate overlapping boxes (IoU >= ``--iou``) into one
  averaged box.

Reads/writes the same ``prelabels.json`` format used by ``tools/labeler.py``;
the raw input is kept as ``<name>.raw.json``.
"""

from __future__ import annotations

import argparse
import json
import shutil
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


def merge_clusters(boxes: list[list[float]], iou_thresh: float) -> list[list[float]]:
    n = len(boxes)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if iou(boxes[i], boxes[j]) >= iou_thresh:
                parent[find(i)] = find(j)
    groups: dict[int, list[list[float]]] = {}
    for i, b in enumerate(boxes):
        groups.setdefault(find(i), []).append(b)
    out = []
    for grp in groups.values():
        out.append([round(sum(v) / len(grp), 1) for v in zip(*grp)])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--prelabels", default="data/training/prelabels.json")
    ap.add_argument("--frames", default="data/training/frames")
    ap.add_argument("--iou", type=float, default=0.35)
    ap.add_argument("--max-area-frac", type=float, default=0.08)
    ap.add_argument("--max-boxes", type=int, default=4)
    args = ap.parse_args()

    p = Path(args.prelabels)
    raw = json.loads(p.read_text())
    raw_copy = p.with_suffix(".raw.json")
    if not raw_copy.exists():
        shutil.copy2(p, raw_copy)

    sizes: dict[str, tuple[int, int]] = {}
    cleaned: dict[str, list] = {}
    dropped = merged = 0
    for name, boxes in raw.items():
        fp = Path(args.frames) / name
        if name in sizes:
            w, h = sizes[name]
        else:
            try:
                with Image.open(fp) as im:
                    w, h = im.size
            except Exception:
                cleaned[name] = []
                continue
            sizes[name] = (w, h)
        frame_area = float(w * h)
        kept = []
        for b in boxes:
            area = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
            if area / frame_area > args.max_area_frac:
                dropped += 1
                continue
            if (b[2] - b[0]) < 8 or (b[3] - b[1]) < 8:
                dropped += 1
                continue
            kept.append([float(v) for v in b])
        before = len(kept)
        if kept:
            kept = merge_clusters(kept, args.iou)
        merged += before - len(kept)
        cleaned[name] = kept[: args.max_boxes]

    p.write_text(json.dumps(cleaned))
    from collections import Counter

    print(f"cleaned {len(cleaned)} frames: dropped {dropped} big/small, merged {merged} duplicates")
    print("box-count distribution:", dict(Counter(len(v) for v in cleaned.values())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
