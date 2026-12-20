#!/usr/bin/env python3
"""Run a cat detector over extracted video frames and save boxes as JSON.

Methods
-------
``yolo26n``         stock COCO YOLO26n (zero-shot "cat" class)
``yolo26m_catio``   our fine-tuned catio YOLO26m (daytime training data)
``grounding_dino``  Grounding DINO tiny, open-vocab prompt "cat." (transformers,
                    torchvision-free preprocessing via tools/grounding_dino.py)

Example::

    python tools/video_detect.py --method yolo26m_catio --device 0 --conf 0.25
    python tools/video_detect.py --method grounding_dino --device cuda --conf 0.25

Result file: ``data/video_pipeline/results/<method>.json``::

    {"method": ..., "model": ..., "conf": ..., "device": ...,
     "frames": {"<frame>.jpg": {"boxes": [[x1,y1,x2,y2],...],
                                "scores": [...], "ms": 12.3}, ...}}
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
YOLO_MODELS = {
    "yolo26n": str(ROOT / "models" / "yolo26n.pt"),
    "yolo26m_catio": str(
        ROOT / "runs" / "detect" / "data" / "training" / "runs"
        / "yolo26m-catio-gpu" / "weights" / "best.pt"
    ),
    "yolo26x_video": str(ROOT / "runs" / "yolo26x" / "video" / "weights" / "best.pt"),
}


def _load_result(out: Path, meta: dict) -> dict:
    if out.exists():
        try:
            d = json.loads(out.read_text())
            if d.get("method") == meta["method"]:
                return d
        except Exception:
            pass
    return {**meta, "frames": {}}


def _save(out: Path, data: dict) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data))


def run_yolo(method: str, frames: list[Path], device: str, conf: float,
             out: Path, resume: bool) -> dict:
    from ultralytics import YOLO
    import cv2

    meta = {"method": method, "model": YOLO_MODELS[method], "conf": conf,
            "device": device, "imgsz": 640}
    data = _load_result(out, meta)
    if not resume:
        data = {**meta, "frames": {}}
    done = data["frames"]
    todo = [f for f in frames if f.name not in done]
    print(f"[{method}] {len(todo)} frames to run on device={device}")
    if not todo:
        return data
    model = YOLO(YOLO_MODELS[method])
    t0 = time.time()
    for i, f in enumerate(todo, 1):
        img = cv2.imread(str(f))
        if img is None:
            continue
        t = time.time()
        r = model.predict(img, imgsz=640, device=device, conf=conf, verbose=False)[0]
        ms = round((time.time() - t) * 1000, 1)
        boxes, scores = [], []
        if r.boxes is not None and len(r.boxes):
            for bb, cf, cl in zip(r.boxes.xyxy.cpu().numpy(),
                                  r.boxes.conf.cpu().numpy(),
                                  r.boxes.cls.cpu().numpy()):
                if str(r.names[int(cl)]) == "cat":
                    boxes.append([round(float(v), 1) for v in bb])
                    scores.append(round(float(cf), 3))
        done[f.name] = {"boxes": boxes, "scores": scores, "ms": ms}
        if i % 50 == 0 or i == len(todo):
            _save(out, data)
            print(f"[{method}] {i}/{len(todo)}  ({(time.time()-t0)/i:.2f}s/frame)")
    _save(out, data)
    return data


def run_grounding_dino(frames: list[Path], device: str, conf: float,
                       out: Path, resume: bool, method: str = "grounding_dino") -> dict:
    import torch
    from PIL import Image
    from transformers import AutoModelForZeroShotObjectDetection, AutoTokenizer

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from grounding_dino import postprocess, prepare_pixel_values, tokenize

    MODEL_ID = "IDEA-Research/grounding-dino-tiny"
    meta = {"method": method, "model": MODEL_ID, "conf": conf,
            "device": device, "prompt": "cat."}
    data = _load_result(out, meta)
    if not resume:
        data = {**meta, "frames": {}}
    done = data["frames"]
    todo = [f for f in frames if f.name not in done]
    print(f"[{method}] {len(todo)} frames to run on device={device}")
    if not todo:
        return data

    dev = torch.device(device)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID).to(dev).eval()
    enc = tokenize(tok, "cat.", dev)
    t0 = time.time()
    for i, f in enumerate(todo, 1):
        im = Image.open(f).convert("RGB")
        pv, pm, _ = prepare_pixel_values(im, dev)
        t = time.time()
        with torch.no_grad():
            out_t = model(pixel_values=pv, pixel_mask=pm, **enc)
        res = postprocess(out_t, enc["input_ids"].cpu(), tok,
                          conf, conf, [im.size[::-1]])[0]
        ms = round((time.time() - t) * 1000, 1)
        boxes, scores = [], []
        for s, lbl, bb in zip(res["scores"].tolist(), res["labels"], res["boxes"].tolist()):
            if str(lbl).strip().lower().rstrip(".") == "cat":
                boxes.append([round(float(v), 1) for v in bb])
                scores.append(round(float(s), 3))
        done[f.name] = {"boxes": boxes, "scores": scores, "ms": ms}
        if i % 25 == 0 or i == len(todo):
            _save(out, data)
            print(f"[{method}] {i}/{len(todo)}  ({(time.time()-t0)/i:.2f}s/frame)")
    _save(out, data)
    return data


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--method", required=True,
                    choices=["yolo26n", "yolo26m_catio", "yolo26x_video", "grounding_dino"])
    ap.add_argument("--frames", default="data/video_pipeline/frames")
    ap.add_argument("--out", default="data/video_pipeline/results")
    ap.add_argument("--device", default="0", help="0 for yolo (GPU), cuda for dino")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    frames = sorted(Path(args.frames).glob("*.jpg"))
    out = Path(args.out) / f"{args.method}.json"
    resume = not args.no_resume
    if args.method == "grounding_dino":
        run_grounding_dino(frames, args.device, args.conf, out, resume)
    else:
        run_yolo(args.method, frames, args.device, args.conf, out, resume)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
