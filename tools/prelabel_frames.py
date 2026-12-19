#!/usr/bin/env python3
"""Pre-label collected frames with Grounding DINO ("cat." prompt).

Produces ``data/training/prelabels.json`` — a map
``filename -> [[x1, y1, x2, y2], ...]`` in original-image pixels — which the
labeler (``tools/labeler.py --prelabels ...``) loads for frames that don't
have a label file yet, so a human only confirms/adjusts a handful of boxes.

Runs on CPU (X470); ~5 s/frame at 2560x1440. Saves incrementally so it can
be stopped and resumed.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

MODEL_ID = "IDEA-Research/grounding-dino-tiny"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frames", default="data/training/frames")
    ap.add_argument("--out", default="data/training/prelabels.json")
    ap.add_argument("--threshold", type=float, default=0.18)
    ap.add_argument("--text-threshold", type=float, default=0.18)
    ap.add_argument("--text", default="cat.")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--start", type=int, default=0)
    args = ap.parse_args()

    frames = sorted(Path(args.frames).glob("*.jpg"))
    if args.limit:
        frames = frames[: args.limit]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prelabels: dict = {}
    if out_path.exists():
        try:
            prelabels = json.loads(out_path.read_text())
        except Exception:
            prelabels = {}

    todo = [p for p in frames[args.start:]]
    print(f"{len(todo)} frames to process ({len(prelabels)} already have prelabels)")

    t0 = time.time()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID)
    model.eval()
    print(f"model ready in {time.time()-t0:.1f}s")

    torch.set_num_threads(max(1, min(16, torch.get_num_threads())))
    done = 0
    for p in todo:
        if p.name in prelabels:
            continue
        image = Image.open(p).convert("RGB")
        inputs = processor(images=image, text=args.text, return_tensors="pt")
        with torch.no_grad():
            outputs = model(**inputs)
        res = processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=args.threshold,
            text_threshold=args.text_threshold,
            target_sizes=[image.size[::-1]],
        )[0]
        boxes = []
        scores = []
        for score, label, box in zip(res["scores"], res["labels"], res["boxes"]):
            if isinstance(label, str):
                lbl = label.strip().lower().rstrip(".")
            else:
                lbl = str(label)
            if lbl != "cat":
                continue
            boxes.append([round(float(v), 1) for v in box])
            scores.append(round(float(score), 3))
        prelabels[p.name] = boxes
        done += 1
        if done % 5 == 0 or done == len(todo):
            out_path.write_text(json.dumps(prelabels))
            print(f"[{done}] {p.name}: {len(boxes)} box(es) {scores}  (~{(time.time()-t0)/done:.1f}s/frame)")
    out_path.write_text(json.dumps(prelabels))
    print(f"wrote {out_path} ({len(prelabels)} entries)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
