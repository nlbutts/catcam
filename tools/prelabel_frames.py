#!/usr/bin/env python3
"""Pre-label collected frames with Grounding DINO ("cat." prompt).

Writes ``data/training/prelabels_raw.json``:
``filename -> {"boxes": [[x1,y1,x2,y2], ...], "scores": [0.81, ...]}`` in
original-image pixels. ``tools/clean_prelabels.py`` turns that into the
cleaned ``prelabels.json`` used by the labeler (``tools/labeler.py``).

Uses ``tools/grounding_dino.py`` (torchvision-free preprocessing) so it
works with plain torch/torchvision-less environments, including ROCm builds.

Runs on CPU or GPU (``--device cuda``; ROCm also shows up as cuda in torch);
saves incrementally so it can be stopped and resumed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grounding_dino import postprocess, prepare_pixel_values, tokenize  # noqa: E402

MODEL_ID = "IDEA-Research/grounding-dino-tiny"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frames", default="data/training/frames")
    ap.add_argument("--out", default="data/training/prelabels_raw.json")
    ap.add_argument("--threshold", type=float, default=0.12)
    ap.add_argument("--text-threshold", type=float, default=0.12)
    ap.add_argument("--text", default="cat.")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:0")
    ap.add_argument("--half", action="store_true", help="fp16 on GPU")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--start", type=int, default=0)
    args = ap.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)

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
    print(f"{len(todo)} frames to process on {dev} ({len(prelabels)} already done)")

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID)
    model.to(dev).eval()
    if args.half and dev.type == "cuda":
        model.half()
    enc = tokenize(tokenizer, args.text, dev)
    print(f"model ready on {dev} in {time.time()-t0:.1f}s")
    if dev.type == "cpu":
        torch.set_num_threads(max(1, min(16, torch.get_num_threads())))

    done = 0
    t_run = time.time()
    for p in todo:
        if p.name in prelabels:
            continue
        image = Image.open(p).convert("RGB")
        pixel_values, pixel_mask, _ = prepare_pixel_values(image, dev)
        if args.half and dev.type == "cuda":
            pixel_values = pixel_values.half()
        with torch.no_grad():
            outputs = model(
                pixel_values=pixel_values,
                pixel_mask=pixel_mask,
                input_ids=enc["input_ids"],
                attention_mask=enc.get("attention_mask"),
                token_type_ids=enc.get("token_type_ids"),
            )
        res = postprocess(
            outputs, enc["input_ids"].cpu(), tokenizer,
            args.threshold, args.text_threshold, [image.size[::-1]],
        )[0]
        boxes, scores = [], []
        for score, label, box in zip(res["scores"], res["labels"], res["boxes"]):
            lbl = label.strip().lower().rstrip(".") if isinstance(label, str) else str(label)
            if lbl != "cat":
                continue
            boxes.append([round(float(v), 1) for v in box])
            scores.append(round(float(score), 3))
        prelabels[p.name] = {"boxes": boxes, "scores": scores}
        done += 1
        if done % 10 == 0 or done == len(todo):
            out_path.write_text(json.dumps(prelabels))
            print(f"[{done}] {p.name}: {len(boxes)} box(es) {scores} "
                  f"(~{(time.time()-t_run)/done:.2f}s/frame)")
    out_path.write_text(json.dumps(prelabels))
    print(f"wrote {out_path} ({len(prelabels)} entries, {time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
