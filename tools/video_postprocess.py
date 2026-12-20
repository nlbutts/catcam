#!/usr/bin/env python3
"""Post-process a video_detect.py results file: score filter, area cap, NMS.

Grounding DINO in particular emits overlapping duplicate boxes and huge
"background" boxes (netting/ramp). This applies, per frame:

* drop boxes with score < ``--min-score``
* drop boxes covering more than ``--max-area`` of the frame
* greedy NMS (score-ordered) at ``--nms-iou``

Example::

    python tools/video_postprocess.py \\
        --in data/video_pipeline/results/grounding_dino.json \\
        --out data/video_pipeline/results_post/grounding_dino.json \\
        --min-score 0.25 --max-area 0.25 --nms-iou 0.5
"""

from __future__ import annotations

import argparse
import json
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-score", type=float, default=0.25)
    ap.add_argument("--max-area", type=float, default=0.25,
                    help="max box area as fraction of the frame")
    ap.add_argument("--nms-iou", type=float, default=0.5)
    ap.add_argument("--width", type=int, default=2560)
    ap.add_argument("--height", type=int, default=1440)
    args = ap.parse_args()

    src = json.loads(Path(args.src).read_text())
    frame_area = float(args.width * args.height)
    out = {k: v for k, v in src.items() if k != "frames"}
    out.update({"postprocess": vars(args), "frames": {}})
    kept_total = dropped_total = 0
    for name, e in src.get("frames", {}).items():
        items = list(zip(e.get("boxes", []), e.get("scores", [1.0] * len(e.get("boxes", [])))))
        items = [(b, s) for b, s in items if s >= args.min_score]
        items = [(b, s) for b, s in items
                 if max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) <= args.max_area * frame_area]
        items.sort(key=lambda t: -t[1])
        kept: list[tuple[list[float], float]] = []
        for b, s in items:
            if any(iou(b, k[0]) >= args.nms_iou for k in kept):
                continue
            kept.append((b, s))
        dropped_total += len(e.get("boxes", [])) - len(kept)
        kept_total += len(kept)
        out["frames"][name] = {"boxes": [k[0] for k in kept],
                               "scores": [k[1] for k in kept],
                               "ms": e.get("ms")}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"postprocessed {len(out['frames'])} frames: kept {kept_total}, dropped {dropped_total} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
