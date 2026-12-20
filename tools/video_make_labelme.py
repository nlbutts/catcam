#!/usr/bin/env python3
"""Build a LabelMe dataset (images + JSON sidecars) from video detections.

For every extracted frame in ``--frames`` writes a LabelMe rectangle shape
for each cat:
* frames present in ``--llm`` (LLM-labeled reference frames) use the LLM's
  boxes (description "cat · llm-reference");
* all other frames use the chosen detector method's boxes from
  ``--results/<method>.json`` (description "cat · <method> <score>").

Images are hard-linked (or symlinked/copied as fallback) into ``--out`` next
to their JSON sidecar so the folder can be opened directly with::

    .venv-labelme/bin/labelme data/video_pipeline/labelme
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
    ap.add_argument("--llm", default="data/video_pipeline/llm_labels.json")
    ap.add_argument("--method", default="yolo26m_catio")
    ap.add_argument("--out", default="data/video_pipeline/labelme")
    ap.add_argument("--min-score", type=float, default=0.0)
    ap.add_argument("--no-llm", action="store_true",
                    help="ignore LLM reference labels, use detector for all")
    args = ap.parse_args()

    frames_dir = Path(args.frames)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    llm = {}
    if not args.no_llm and Path(args.llm).exists():
        llm = json.loads(Path(args.llm).read_text())["frames"]

    result_path = Path(args.results) / f"{args.method}.json"
    det = {"frames": {}}
    if result_path.exists():
        det = json.loads(result_path.read_text())
    else:
        print(f"WARN: {result_path} missing; only LLM frames will be labeled")

    sizes = {}
    imgs = sorted(frames_dir.glob("*.jpg"))
    if not imgs:
        print("no frames")
        return 1
    W, H = Image.open(imgs[0]).size
    sizes = (W, H)

    n_shapes = n_llm_frames = n_det_frames = 0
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
        if name in llm:
            for b in llm[name]["boxes"]:
                x1, y1, x2, y2 = [float(v) for v in b]
                shapes.append({
                    "label": "cat",
                    "points": [[round(x1, 1), round(y1, 1)], [round(x2, 1), round(y2, 1)]],
                    "group_id": None, "description": "cat · llm-reference",
                    "shape_type": "rectangle", "flags": {}, "mask": None,
                })
            n_llm_frames += 1
        else:
            entry = det["frames"].get(name)
            if entry:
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
                n_det_frames += 1
        n_shapes += len(shapes)
        payload = {
            "version": LABELME_VERSION, "flags": {}, "shapes": shapes,
            "imagePath": name, "imageData": None,
            "imageHeight": H, "imageWidth": W,
        }
        (out / (img.stem + ".json")).write_text(json.dumps(payload, indent=1))

    print(f"labelme dataset -> {out}: {len(imgs)} frames, {n_shapes} cat shapes "
          f"({n_llm_frames} LLM frames, {n_det_frames} {args.method} frames)")
    print(f"open with: .venv-labelme/bin/labelme {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
