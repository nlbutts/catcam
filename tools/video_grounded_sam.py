#!/usr/bin/env python3
"""Grounded SAM: turn detector boxes into segmentation masks + polygons.

Box prompts per frame come from:
* ``--llm`` (LLM-labeled reference frames, when present) — more accurate boxes
* otherwise ``--boxes`` (post-processed detector results json, default:
  results_post/grounding_dino.json)

For each box, SAM (facebook/sam-vit-base) returns 3 candidate masks; the one
with the highest predicted IoU is kept, converted with
cv2.findContours + approxPolyDP into a polygon in original pixel coords.

Output: ``data/video_pipeline/results_sam/grounded_sam.json``::

    {"method": "grounded_sam", "model": "facebook/sam-vit-base",
     "frames": {"<frame>.jpg": {"ms": 210.5, "polygons": [
        {"points": [[x, y], ...], "iou": 0.95, "area": 52855,
         "box": [x1, y1, x2, y2], "source": "llm" | "grounding_dino",
         "score": 0.32}, ...]}}}
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def mask_to_polygon(mask: np.ndarray, eps: float = 2.5) -> list[list[float]] | None:
    """Largest external contour of a boolean mask as [[x, y], ...]."""
    m = (mask.astype(np.uint8) * 255)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    if cv2.contourArea(c) < 50:
        return None
    c = cv2.approxPolyDP(c, eps, True)
    pts = c.reshape(-1, 2).astype(float)
    if len(pts) < 3:
        return None
    return [[round(float(x), 1), round(float(y), 1)] for x, y in pts]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frames", default="data/video_pipeline/frames")
    ap.add_argument("--llm", default="data/video_pipeline/llm_labels.json")
    ap.add_argument("--boxes", default="data/video_pipeline/results_post/grounding_dino.json")
    ap.add_argument("--out", default="data/video_pipeline/results_sam/grounded_sam.json")
    ap.add_argument("--model", default="facebook/sam-vit-base")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--min-mask-area", type=int, default=150)
    args = ap.parse_args()

    import torch
    from transformers import SamModel, SamProcessor

    frames = sorted(Path(args.frames).glob("*.jpg"))
    llm = {}
    if Path(args.llm).exists():
        llm = json.loads(Path(args.llm).read_text()).get("frames", {})
    det = {}
    if Path(args.boxes).exists():
        det = json.loads(Path(args.boxes).read_text()).get("frames", {})

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result: dict = {"method": "grounded_sam", "model": args.model, "frames": {}}
    if out_path.exists():
        try:
            old = json.loads(out_path.read_text())
            if old.get("model") == args.model:
                result = old
        except Exception:
            pass
    done = result["frames"]

    proc = SamProcessor.from_pretrained(args.model)
    model = SamModel.from_pretrained(args.model).to(args.device).eval()
    print(f"SAM ready on {args.device}; {len(frames)} frames ({len(done)} cached)")

    t0 = time.time()
    n = 0
    for f in frames:
        if f.name in done:
            continue
        if f.name in llm:
            boxes = [[float(v) for v in b] for b in llm[f.name]["boxes"]]
            scores = [1.0] * len(boxes)
            src = "llm"
        else:
            e = det.get(f.name, {})
            boxes = [[float(v) for v in b] for b in e.get("boxes", [])]
            scores = [float(s) for s in e.get("scores", [1.0] * len(boxes))]
            src = "grounding_dino"

        polys = []
        ms = 0.0
        if boxes:
            im = Image.open(f).convert("RGB")
            inputs = proc(images=im, input_boxes=[[boxes]], return_tensors="pt")
            inputs = {k: v.to(args.device) for k, v in inputs.items()}
            t = time.time()
            with torch.no_grad():
                out = model(**inputs)
            ms = round((time.time() - t) * 1000, 1)
            masks = proc.image_processor.post_process_masks(
                out.pred_masks.cpu(), inputs["original_sizes"].cpu(),
                inputs["reshaped_input_sizes"].cpu(),
            )[0]
            iou_scores = out.iou_scores[0].cpu().numpy()
            for i, box in enumerate(boxes):
                best = int(iou_scores[i].argmax())
                m = masks[i, best].numpy() > 0
                area = int(m.sum())
                if area < args.min_mask_area:
                    continue
                poly = mask_to_polygon(m)
                if poly is None:
                    continue
                polys.append({"points": poly, "iou": round(float(iou_scores[i, best]), 3),
                              "area": area, "box": [round(v, 1) for v in box],
                              "source": src, "score": round(float(scores[i]), 3)})
        done[f.name] = {"ms": ms, "polygons": polys}
        n += 1
        if n % 20 == 0 or n == len(frames):
            out_path.write_text(json.dumps(result))
            print(f"[{n}] {f.name}: {len(polys)} polygon(s) "
                  f"(~{(time.time()-t0)/max(n,1):.2f}s/frame)")
    out_path.write_text(json.dumps(result))
    print(f"wrote {out_path} ({len(done)} frames)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
