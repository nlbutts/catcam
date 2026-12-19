#!/usr/bin/env python3
"""Pick a diverse subset of collected frames for labeling / training.

Greedy dedupe: iterate frames chronologically and keep a frame only if it is
sufficiently different (mean abs difference on a small grayscale thumbnail)
from the last kept frame, capped at ``--max`` frames. Writes a text file with
one frame file name per line (sorted chronologically).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

THUMB = (320, 180)


def thumb(path: Path) -> np.ndarray | None:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    return cv2.resize(img, THUMB, interpolation=cv2.INTER_AREA).astype(np.int16)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frames", default="data/training/frames")
    ap.add_argument("--out-list", default="data/training/selected.txt")
    ap.add_argument("--threshold", type=float, default=2.5,
                    help="min mean-abs thumbnail diff vs last kept frame")
    ap.add_argument("--max", type=int, default=400)
    args = ap.parse_args()

    frames = sorted(Path(args.frames).glob("*.jpg"))
    kept: list[str] = []
    last: np.ndarray | None = None
    total = len(frames)
    for i, p in enumerate(frames):
        t = thumb(p)
        if t is None:
            continue
        if last is None or float(np.abs(t - last).mean()) >= args.threshold:
            kept.append(p.name)
            last = t
            if len(kept) >= args.max:
                break
    out = Path(args.out_list)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(kept) + ("\n" if kept else ""))
    print(f"scanned {total} frames -> kept {len(kept)} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
