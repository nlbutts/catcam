#!/usr/bin/env python3
"""Convert LabelMe annotations to YOLO detection labels.

Reads every ``<stem>.json`` in ``--labelme`` (alongside its image, the
LabelMe dataset folder) and writes ``<stem>.txt`` to ``--out`` in YOLO
format: ``<class> <cx> <cy> <w> <h>`` normalized 0..1.

* ``rectangle`` / ``polygon`` / ``circle`` shapes are converted to their
  bounding box; unknown labels are skipped with a warning.
* Label names are matched case-insensitively against ``--classes``
  (default: ``cat`` -> class 0).
* A json with no matching shapes becomes an empty txt (negative sample).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image


def shape_bbox(shape: dict) -> tuple[float, float, float, float] | None:
    pts = shape.get("points") or []
    if not pts:
        return None
    xs = [float(p[0]) for p in pts]
    ys = [float(p[1]) for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--labelme", default="data/training/labelme")
    ap.add_argument("--out", default="data/training/labels")
    ap.add_argument("--classes", default="cat", help="comma separated class names")
    ap.add_argument("--min-side", type=float, default=2.0)
    args = ap.parse_args()

    src = Path(args.labelme)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    classes = {c.strip().lower(): i for i, c in enumerate(args.classes.split(",")) if c.strip()}

    n_files = n_boxes = n_empty = n_skipped = 0
    for jf in sorted(src.glob("*.json")):
        try:
            data = json.loads(jf.read_text())
        except Exception as exc:  # noqa: BLE001
            print(f"WARN: skipping {jf.name}: {exc}")
            continue
        W = data.get("imageWidth")
        H = data.get("imageHeight")
        if not W or not H:
            imgp = src / data.get("imagePath", jf.with_suffix(".jpg").name)
            with Image.open(imgp) as im:
                W, H = im.size
        lines = []
        for shape in data.get("shapes") or []:
            label = str(shape.get("label", "")).strip().lower()
            if label not in classes:
                print(f"WARN: {jf.name}: skipping label {label!r}")
                n_skipped += 1
                continue
            bbox = shape_bbox(shape)
            if bbox is None:
                continue
            x1, y1, x2, y2 = bbox
            x1, x2 = sorted((max(0.0, min(W, x1)), max(0.0, min(W, x2))))
            y1, y2 = sorted((max(0.0, min(H, y1)), max(0.0, min(H, y2))))
            if (x2 - x1) < args.min_side or (y2 - y1) < args.min_side:
                continue
            cx, cy = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
            bw, bh = (x2 - x1) / W, (y2 - y1) / H
            lines.append(f"{classes[label]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        (out / (jf.stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
        n_files += 1
        n_boxes += len(lines)
        if not lines:
            n_empty += 1
    print(f"converted {n_files} labelme files -> {out} ({n_boxes} boxes, "
          f"{n_empty} empty, {n_skipped} shapes skipped)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
