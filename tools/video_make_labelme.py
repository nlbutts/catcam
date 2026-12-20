#!/usr/bin/env python3
"""Build a LabelMe dataset (images + JSON sidecars) from video detections.

Shapes per frame, in priority order:
1. ``--polygons`` (grounded_sam.json) — polygon shapes (segmentation masks)
   with description ``cat · grounded_sam · <source> · iou <x>``;
2. ``--llm`` reference frames — rectangle shapes from LLM visual labels;
3. ``--results/<method>.json`` — rectangle shapes from the detector.

Images are hard-linked (or symlinked/copied as fallback) into ``--out`` next
to their JSON sidecar so the folder can be opened directly with::

    .venv-labelme/bin/labelme data/video_pipeline/labelme

Optionally ``--seg-out`` writes YOLO-seg polygon labels
(``<class> x1 y1 x2 y2 ...`` normalized 0..1) for segmentation training.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from PIL import Image

LABELME_VERSION = "7.11.1"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frames", default="data/video_pipeline/frames")
    ap.add_argument("--results", default="data/video_pipeline/results")
    ap.add_argument("--polygons", default="",
                    help="grounded_sam.json with polygon masks")
    ap.add_argument("--llm", default="data/video_pipeline/llm_labels.json")
    ap.add_argument("--method", default="yolo26m_catio")
    ap.add_argument("--out", default="data/video_pipeline/labelme")
    ap.add_argument("--seg-out", default="", help="optional YOLO-seg labels dir")
    ap.add_argument("--min-score", type=float, default=0.0)
    ap.add_argument("--no-llm", action="store_true",
                    help="ignore LLM reference labels")
    args = ap.parse_args()

    frames_dir = Path(args.frames)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seg_out = Path(args.seg_out) if args.seg_out else None

    llm = {}
    if not args.no_llm and Path(args.llm).exists():
        llm = json.loads(Path(args.llm).read_text())["frames"]

    polys = {}
    if args.polygons and Path(args.polygons).exists():
        polys = json.loads(Path(args.polygons).read_text()).get("frames", {})

    result_path = Path(args.results) / f"{args.method}.json"
    det = {"frames": {}}
    if result_path.exists():
        det = json.loads(result_path.read_text())
    else:
        print(f"WARN: {result_path} missing; only polygons/LLM frames will be labeled")

    imgs = sorted(frames_dir.glob("*.jpg"))
    if not imgs:
        print("no frames")
        return 1
    W, H = Image.open(imgs[0]).size

    counts = {"poly": 0, "llm": 0, "det": 0, "frames": 0}
    for img in imgs:
        name = img.name
        dst_img = out / name
        if not dst_img.exists():
            try:
                os.link(img, dst_img)
            except OSError:
                try:
                    os.symlink(os.path.relpath(img, out), dst_img)
                except OSError:
                    shutil.copy2(img, dst_img)
        shapes = []
        seg_lines = []

        if name in polys:
            # Polygons are authoritative for this frame (may be empty = no cats).
            for p in polys[name].get("polygons", []):
                pts = [[round(float(x), 1), round(float(y), 1)] for x, y in p["points"]]
                shapes.append({
                    "label": "cat", "points": pts,
                    "group_id": None,
                    "description": f"cat · grounded_sam · {p.get('source','?')} · iou {float(p.get('iou',0)):.2f}",
                    "shape_type": "polygon", "flags": {}, "mask": None,
                })
                seg_lines.append("0 " + " ".join(
                    f"{min(1.0, max(0.0, x / W)):.6f} {min(1.0, max(0.0, y / H)):.6f}"
                    for x, y in pts))
            counts["poly"] += 1
        elif name in llm and not args.no_llm:
            for b in llm[name]["boxes"]:
                x1, y1, x2, y2 = [float(v) for v in b]
                shapes.append({
                    "label": "cat",
                    "points": [[round(x1, 1), round(y1, 1)], [round(x2, 1), round(y2, 1)]],
                    "group_id": None, "description": "cat · llm-reference",
                    "shape_type": "rectangle", "flags": {}, "mask": None,
                })
            counts["llm"] += 1
        else:
            entry = det["frames"].get(name)
            if entry and entry.get("boxes"):
                for b, s in zip(entry["boxes"], entry.get("scores", [1.0] * len(entry["boxes"]))):
                    if s < args.min_score:
                        continue
                    x1, y1, x2, y2 = [float(v) for v in b]
                    shapes.append({
                        "label": "cat",
                        "points": [[round(x1, 1), round(y1, 1)], [round(x2, 1), round(y2, 1)]],
                        "group_id": None,
                        "description": f"cat · {args.method} {float(s):.2f}",
                        "shape_type": "rectangle", "flags": {}, "mask": None,
                    })
                counts["det"] += 1

        payload = {
            "version": LABELME_VERSION, "flags": {}, "shapes": shapes,
            "imagePath": name, "imageData": None,
            "imageHeight": H, "imageWidth": W,
        }
        (out / (img.stem + ".json")).write_text(json.dumps(payload, indent=1))
        if seg_out is not None:
            seg_out.mkdir(parents=True, exist_ok=True)
            (seg_out / (img.stem + ".txt")).write_text(
                "\n".join(seg_lines) + ("\n" if seg_lines else ""))
        counts["frames"] += 1

    print(f"labelme dataset -> {out}: {counts['frames']} frames "
          f"({counts['poly']} grounded-SAM frames, {counts['llm']} LLM fallback, "
          f"{counts['det']} detector fallback)")
    if seg_out is not None:
        print(f"YOLO-seg labels -> {seg_out}")
    print(f"open with: .venv-labelme/bin/labelme {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
