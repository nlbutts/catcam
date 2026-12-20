#!/usr/bin/env python3
"""Run the fine-tuned YOLO26x model over the raw video clips and save output.

For each input video:
* every frame is passed through the detector (GPU, imgsz 640, ``--conf``),
* cat boxes are drawn (box + "cat <score>") on a scaled output frame,
* an annotated H.264 MP4 is encoded (default 1280x720, faststart),
* per-frame detections (original-resolution pixel boxes + scores + time) are
  written next to it as ``<stem>_detections.json``.

Example::

    python tools/video_annotate.py --videos "data/1797*.mp4" \\
        --model runs/yolo26x/video/weights/best.pt \\
        --out data/video_pipeline/output --conf 0.45
"""

from __future__ import annotations

import argparse
import glob
import json
import subprocess
import time
from pathlib import Path

import cv2


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--videos", nargs="+", default=["data/1797*.mp4"])
    ap.add_argument("--model", default="runs/yolo26x/video/weights/best.pt")
    ap.add_argument("--out", default="data/video_pipeline/output")
    ap.add_argument("--conf", type=float, default=0.45)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out-height", type=int, default=720)
    ap.add_argument("--crf", type=int, default=26)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    from ultralytics import YOLO

    paths: list[Path] = []
    for pattern in args.videos:
        paths.extend(Path(p) for p in sorted(glob.glob(pattern)))
    if not paths:
        print("no videos matched", args.videos)
        return 1

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.model)
    names = model.names

    for video in paths:
        out_mp4 = out_dir / f"{video.stem}_annotated.mp4"
        out_json = out_dir / f"{video.stem}_detections.json"
        if args.skip_existing and out_mp4.exists() and out_json.exists():
            print(f"skip (exists): {out_mp4.name}")
            continue

        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            print(f"WARN: cannot open {video}")
            continue
        fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        oh = args.out_height
        ow = int(round(w * oh / h))
        scale = ow / w

        cmd = [
            "ffmpeg", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{ow}x{oh}",
            "-r", f"{fps}", "-i", "-",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", str(args.crf),
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

        frames = []
        n = 0
        with_cat = 0
        t0 = time.time()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            r = model.predict(frame, imgsz=640, device=args.device,
                              conf=args.conf, verbose=False)[0]
            boxes, scores = [], []
            if r.boxes is not None and len(r.boxes):
                for bb, cf, cl in zip(r.boxes.xyxy.cpu().numpy(),
                                      r.boxes.conf.cpu().numpy(),
                                      r.boxes.cls.cpu().numpy()):
                    if str(names[int(cl)]) == "cat":
                        boxes.append([round(float(v), 1) for v in bb])
                        scores.append(round(float(cf), 3))
            frames.append({"frame": n, "t": round(n / fps, 3),
                           "boxes": boxes, "scores": scores})
            if boxes:
                with_cat += 1

            vis = cv2.resize(frame, (ow, oh), interpolation=cv2.INTER_AREA)
            for (x1, y1, x2, y2), s in zip(boxes, scores):
                p1 = (int(x1 * scale), int(y1 * scale))
                p2 = (int(x2 * scale), int(y2 * scale))
                cv2.rectangle(vis, p1, p2, (80, 255, 100), 2)
                label = f"cat {s:.2f}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                top = max(p1[1] - th - 8, 0)
                cv2.rectangle(vis, (p1[0], top), (p1[0] + tw + 6, top + th + 6),
                              (80, 255, 100), -1)
                cv2.putText(vis, label, (p1[0] + 3, top + th + 1),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
            proc.stdin.write(vis.tobytes())
            n += 1
            if n % 200 == 0:
                print(f"[{video.name}] {n} frames ({(time.time()-t0)/n*1000:.0f} ms/frame, "
                      f"{(time.time()-t0)/n*20:.2f} ms/20fps-frame)", flush=True)
        cap.release()
        proc.stdin.close()
        proc.wait()

        payload = {
            "video": video.name, "model": args.model, "conf": args.conf,
            "fps": fps, "width": w, "height": h,
            "frames_processed": n, "frames_with_cat": with_cat,
            "seconds": round(time.time() - t0, 1),
            "frames": frames,
        }
        out_json.write_text(json.dumps(payload))
        print(f"[{video.name}] done: {n} frames, {with_cat} with cat(s), "
              f"{out_mp4.name} ({out_mp4.stat().st_size/1e6:.1f} MB), "
              f"{out_json.name}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
