#!/usr/bin/env python3
"""Compare cat detectors on the video frames against LLM-labeled reference frames.

Inputs
------
* ``data/video_pipeline/results/<method>.json`` — output of video_detect.py
* ``data/video_pipeline/llm_labels.json`` — reference labels made by visual
  inspection: ``{"frames": {"<frame>.jpg": {"boxes": [[x1,y1,x2,y2], ...]}}}``
  (pixel coordinates; missing frame key = not in the reference set,
  ``boxes: []`` = reference says "no cats")

For each detector on the reference frames: greedy score-ordered matching at
IoU >= ``--iou`` → TP/FP/FN, precision, recall, F1, mean IoU of matches.
Also overall stats over all frames: frames with >=1 / >=2 detections, mean
inference ms. Prints a markdown table and writes comparison.json.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (aa + ab - inter + 1e-9)


def match_frame(preds: list[list[float]], scores: list[float],
                gts: list[list[float]], iou_thr: float):
    """Greedy one-to-one matching sorted by score. Returns (tp, fp, fn, ious)."""
    used = set()
    tp = 0
    ious: list[float] = []
    order = sorted(range(len(preds)), key=lambda i: scores[i] if i < len(scores) else 0, reverse=True)
    for i in order:
        best_j, best_iou = None, 0.0
        for j, g in enumerate(gts):
            if j in used:
                continue
            v = iou(preds[i], g)
            if v > best_iou:
                best_j, best_iou = j, v
        if best_j is not None and best_iou >= iou_thr:
            used.add(best_j)
            tp += 1
            ious.append(best_iou)
    fp = len(preds) - tp
    fn = len(gts) - tp
    return tp, fp, fn, ious


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default="data/video_pipeline/results")
    ap.add_argument("--llm", default="data/video_pipeline/llm_labels.json")
    ap.add_argument("--out", default="data/video_pipeline/comparison.json")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--min-score", type=float, default=0.0,
                    help="ignore detections below this confidence in metrics")
    args = ap.parse_args()

    ref_all = json.loads(Path(args.llm).read_text())["frames"] if Path(args.llm).exists() else {}
    ref = {k: v["boxes"] for k, v in ref_all.items()}
    results = {}
    for p in sorted(Path(args.results).glob("*.json")):
        results[p.stem] = json.loads(p.read_text())

    report = {"reference_frames": len(ref), "iou_threshold": args.iou, "methods": {}}
    table = []

    for method, data in results.items():
        frames = data["frames"]
        # overall stats on all frames
        counts = [len(v["boxes"]) for v in frames.values()]
        ms = [v["ms"] for v in frames.values()]
        overall = {
            "frames": len(frames),
            "frames_with_any": sum(1 for c in counts if c >= 1),
            "frames_with_2plus": sum(1 for c in counts if c >= 2),
            "detection_count_dist": dict(sorted(Counter(counts).items())),
            "mean_ms": round(sum(ms) / max(len(ms), 1), 1),
        }
        # reference metrics
        TP = FP = FN = 0
        all_ious: list[float] = []
        per_frame = {}
        for name, gts in ref.items():
            entry = frames.get(name, {"boxes": [], "scores": []})
            preds, scores = [], []
            for b, s in zip(entry["boxes"], entry.get("scores", [1.0] * len(entry["boxes"]))):
                if s >= args.min_score:
                    preds.append(b); scores.append(s)
            tp, fp, fn, ious = match_frame(preds, scores, gts, args.iou)
            TP += tp; FP += fp; FN += fn
            all_ious.extend(ious)
            per_frame[name] = {"tp": tp, "fp": fp, "fn": fn, "gt": len(gts), "pred": len(preds)}
        prec = TP / (TP + FP) if TP + FP else 0.0
        rec = TP / (TP + FN) if TP + FN else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        ref_metrics = {
            "tp": TP, "fp": FP, "fn": FN,
            "precision": round(prec, 3), "recall": round(rec, 3), "f1": round(f1, 3),
            "mean_iou_tp": round(sum(all_ious) / len(all_ious), 3) if all_ious else 0.0,
            "per_frame": per_frame,
        }
        report["methods"][method] = {"overall": overall, "reference": ref_metrics}
        table.append((method, overall, ref_metrics))

    out = Path(args.out)
    out.write_text(json.dumps(report, indent=1))
    print(f"reference frames: {len(ref)} (IoU >= {args.iou}, min score {args.min_score})\n")
    print("| method | ref P | ref R | ref F1 | mean IoU | TP/FP/FN | any-det | 2+ det | mean ms |")
    print("|---|---|---|---|---|---|---|---|---|")
    for method, ov, rm in table:
        print(f"| {method} | {rm['precision']:.2f} | {rm['recall']:.2f} | {rm['f1']:.2f} | "
              f"{rm['mean_iou_tp']:.2f} | {rm['tp']}/{rm['fp']}/{rm['fn']} | "
              f"{ov['frames_with_any']}/{ov['frames']} | {ov['frames_with_2plus']} | {ov['mean_ms']} |")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
