#!/usr/bin/env python3
"""Convert LabelMe annotations (segmentation masks / polygons) to YOLO labels.

Reads every ``<stem>.json`` in ``--labelme`` (LabelMe dataset folder) and
writes:

* ``--out``      — YOLO detection labels (bbox): ``<class> <cx> <cy> <w> <h>``
* ``--seg-out``  — YOLO segmentation labels (optional):
  ``<class> <x1> <y1> <x2> <y2> ...`` normalized polygon

Supported LabelMe shape types: ``polygon`` (the normal way to hand-label a
segmentation mask in LabelMe), ``mask`` (brush / "convert to mask" shapes,
base64 PNG bitmap), ``rectangle`` and ``circle``.

* Label names are matched case-insensitively against ``--classes``
  (default: ``cat`` -> class 0); other labels are skipped with a warning.
* A json with no matching shapes becomes an empty txt (negative sample).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None


def _mask_decode(mask_b64: str) -> np.ndarray | None:
    try:
        data = base64.b64decode(mask_b64)
        with Image.open(io.BytesIO(data)) as im:
            arr = np.array(im)
        if arr.ndim == 3:
            arr = arr[..., 0]
        return arr > 0
    except Exception:
        return None


def _largest_contour(mask: np.ndarray) -> list[list[float]] | None:
    """Outer contour of a boolean mask (local pixel coords) as [[x, y], ...]."""
    if cv2 is None or not mask.any():
        return None
    m = mask.astype(np.uint8) * 255
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    eps = 0.002 * cv2.arcLength(c, True)
    c = cv2.approxPolyDP(c, eps, True)
    pts = c.reshape(-1, 2).astype(float)
    if len(pts) < 3:
        return None
    return [[float(x), float(y)] for x, y in pts]


def shape_to_geometry(shape: dict, W: int, H: int):
    """Return (bbox, polygon) for a LabelMe shape.

    bbox = (x1, y1, x2, y2) clipped to the image; polygon = list of [x, y]
    points (None if unavailable).
    """
    st = shape.get("shape_type", "polygon")
    pts = shape.get("points") or []
    if not pts:
        return None, None

    if st == "mask" and shape.get("mask"):
        mask = _mask_decode(shape["mask"])
        if mask is None or not mask.any():
            return None, None
        origin = np.array(pts[0], dtype=float)
        rows, cols = np.nonzero(mask)
        x1 = origin[0] + cols.min()
        y1 = origin[1] + rows.min()
        x2 = origin[0] + cols.max() + 1
        y2 = origin[1] + rows.max() + 1
        poly = _largest_contour(mask)
        if poly is not None:
            poly = [[p[0] + origin[0], p[1] + origin[1]] for p in poly]
        return (float(x1), float(y1), float(x2), float(y2)), poly

    xs = [float(p[0]) for p in pts]
    ys = [float(p[1]) for p in pts]
    x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)

    if st == "circle" and len(pts) == 2:
        cx, cy = float(pts[0][0]), float(pts[0][1])
        r = float(np.hypot(float(pts[1][0]) - cx, float(pts[1][1]) - cy))
        x1, y1, x2, y2 = cx - r, cy - r, cx + r, cy + r
        poly = None
    elif st == "rectangle":
        poly = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
    else:  # polygon / linestrip / others: use the points
        poly = [[float(p[0]), float(p[1])] for p in pts]
        if len(poly) < 3:
            poly = None
    return (x1, y1, x2, y2), poly


def _clip_bbox(b, W, H):
    x1, y1, x2, y2 = b
    x1, x2 = sorted((max(0.0, min(W, x1)), max(0.0, min(W, x2))))
    y1, y2 = sorted((max(0.0, min(H, y1)), max(0.0, min(H, y2))))
    return x1, y1, x2, y2


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--labelme", default="data/training/labelme")
    ap.add_argument("--out", default="data/training/labels")
    ap.add_argument("--seg-out", default="", help="optional YOLO-seg labels dir")
    ap.add_argument("--classes", default="cat", help="comma separated class names")
    ap.add_argument("--aliases", default="",
                    help='comma list raw=canonical, e.g. "cat1=cat,cat2=cat"')
    ap.add_argument("--min-side", type=float, default=2.0)
    args = ap.parse_args()

    src = Path(args.labelme)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seg_out = Path(args.seg_out) if args.seg_out else None
    if seg_out:
        seg_out.mkdir(parents=True, exist_ok=True)

    classes = {c.strip().lower(): i for i, c in enumerate(args.classes.split(",")) if c.strip()}
    aliases = {}
    for part in args.aliases.split(","):
        if "=" in part:
            raw, canon = part.split("=", 1)
            aliases[raw.strip().lower()] = canon.strip().lower()

    n_files = n_boxes = n_empty = n_skipped = n_polys = 0
    images_seen: set[str] = set()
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

        lines, seg_lines = [], []
        for shape in data.get("shapes") or []:
            raw_label = str(shape.get("label", "")).strip().lower()
            label = aliases.get(raw_label, raw_label)
            if label not in classes:
                print(f"WARN: {jf.name}: skipping label {raw_label!r}")
                n_skipped += 1
                continue
            bbox, poly = shape_to_geometry(shape, W, H)
            if bbox is None:
                continue
            x1, y1, x2, y2 = _clip_bbox(bbox, W, H)
            if (x2 - x1) < args.min_side or (y2 - y1) < args.min_side:
                continue
            cx, cy = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
            bw, bh = (x2 - x1) / W, (y2 - y1) / H
            cls = classes[label]
            lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            if seg_out is not None and poly is not None and len(poly) >= 3:
                norm = []
                for px, py in poly:
                    nx = min(1.0, max(0.0, px / W))
                    ny = min(1.0, max(0.0, py / H))
                    norm.append(f"{nx:.6f} {ny:.6f}")
                seg_lines.append(f"{cls} " + " ".join(norm))
                n_polys += 1

        (out / (jf.stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
        if seg_out is not None:
            (seg_out / (jf.stem + ".txt")).write_text(
                "\n".join(seg_lines) + ("\n" if seg_lines else "")
            )
        n_files += 1
        n_boxes += len(lines)
        if not lines:
            n_empty += 1
        images_seen.add(jf.stem)

    print(f"converted {n_files} labelme files -> {out} ({n_boxes} boxes, "
          f"{n_empty} empty, {n_skipped} shapes skipped)")
    if seg_out is not None:
        print(f"wrote {n_polys} polygon masks -> {seg_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
