#!/usr/bin/env python3
"""Extract sampled frames from video clips for the cat-detection pipeline.

Produces ``<out>/<video-stem>_<index>.jpg`` (one frame every ``1/fps``
seconds) plus ``<out>/manifest.json`` describing each frame::

    [{"name": "1797776874943_0_0003.jpg",
      "video": "1797776874943_0.mp4",
      "index": 3,
      "t_sec": 3.0}, ...]

Example::

    python tools/video_extract_frames.py --videos data/*.mp4 \\
        --out data/video_pipeline/frames --fps 1
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


def probe(video: Path) -> dict:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,nb_frames,duration",
        "-of", "json", str(video),
    ])
    return json.loads(out)["streams"][0]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--videos", nargs="+", default=["data/*.mp4"],
                    help="video paths/globs (shell-expanded, default data/*.mp4)")
    ap.add_argument("--out", default="data/video_pipeline/frames")
    ap.add_argument("--fps", type=float, default=1.0)
    ap.add_argument("--quality", type=int, default=2, help="ffmpeg -q:v (2=high)")
    args = ap.parse_args()

    import glob

    paths: list[Path] = []
    for pattern in args.videos:
        matches = sorted(glob.glob(pattern))
        paths.extend(Path(m) for m in matches)
    # de-dupe, keep order
    seen = set()
    videos = [p for p in paths if not (p in seen or seen.add(p))]
    if not videos:
        print("no videos matched", args.videos)
        return 1

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []
    for video in videos:
        try:
            info = probe(video)
        except Exception as exc:  # noqa: BLE001
            print(f"WARN: cannot probe {video}: {exc}")
            continue
        # Exact "<stem>_<index>.jpg" match: a plain "<stem>_*.jpg" glob would
        # also catch frames of another video whose name extends this stem
        # (e.g. clip_1_*.jpg matching clip_11_… frames). Stale frames from an
        # earlier run of this video are removed first so the manifest never
        # mixes in frames from a previous --fps extraction.
        stem_re = re.compile(rf"^{re.escape(video.stem)}_(\d+)\.jpg$")
        for stale in (p for p in out.glob("*.jpg") if stem_re.match(p.name)):
            stale.unlink()
        pattern = str(out / f"{video.stem}_%04d.jpg")
        cmd = ["ffmpeg", "-loglevel", "error", "-i", str(video),
               "-vf", f"fps={args.fps}", "-q:v", str(args.quality), pattern]
        subprocess.run(cmd, check=True)
        frames = sorted(
            (p for p in out.glob("*.jpg") if stem_re.match(p.name)),
            key=lambda p: int(stem_re.match(p.name).group(1)),
        )
        for i, f in enumerate(frames):
            manifest.append({
                "name": f.name,
                "video": video.name,
                "index": i,
                "t_sec": round(i / args.fps, 3),
            })
        print(f"{video.name}: {info.get('width')}x{info.get('height')} "
              f"{info.get('r_frame_rate')} -> {len(frames)} frames")

    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"wrote {len(manifest)} frames + manifest -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
