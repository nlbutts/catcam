#!/usr/bin/env python3
"""Collect training frames for fine-tuning the cat detector.

Pulls JPEG frames from a running CatCam MJPEG stream (``/stream.mjpg``) and
saves selected frames to a folder for labeling / YOLO training:

* **motion-triggered** — saves when the frame differs from the last saved
  frame (mean abs difference on a small grayscale thumbnail) and at least
  ``--interval`` seconds have passed since the previous save;
* **heartbeat** — always saves one frame every ``--idle`` seconds, so
  negatives / lighting changes are represented too.

Run it while the camera's live encoder is set to full resolution, e.g.::

    curl -s -X POST http://localhost:8100/api/settings \\
        -H 'Content-Type: application/json' \\
        -d '{"live_width": 2560, "live_height": 1440, "jpeg_quality": 90, "live_fps": 5}'

    python tools/collect_training_frames.py \\
        --out data/training/frames --duration-hours 6 --max 3000

Remember to restore the live settings afterwards.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import signal
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

LOGGER = logging.getLogger("collect")

THUMB_SIZE = (320, 180)


def _iter_mjpeg(url: str, stop: list[bool]):
    """Yield raw JPEG bytes from an MJPEG stream until stopped."""
    while not stop[0]:
        try:
            resp = urllib.request.urlopen(url, timeout=10)
        except Exception as exc:  # noqa: BLE001 - reconnect loop
            LOGGER.warning("stream connect failed: %s", exc)
            time.sleep(2.0)
            continue
        buf = b""
        try:
            while not stop[0]:
                chunk = resp.read(262144)
                if not chunk:
                    break
                buf += chunk
                while True:
                    i = buf.find(b"\xff\xd8")
                    j = buf.find(b"\xff\xd9", i)
                    if i >= 0 and j > i:
                        yield buf[i : j + 2]
                        buf = buf[j + 2 :]
                    else:
                        if i > 0:
                            buf = buf[i:]
                        break
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("stream read failed: %s", exc)
        finally:
            try:
                resp.close()
            except Exception:  # noqa: BLE001
                pass
        if not stop[0]:
            time.sleep(1.0)


def _thumbnail(jpeg: bytes) -> np.ndarray | None:
    arr = np.frombuffer(jpeg, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    return cv2.resize(img, THUMB_SIZE, interpolation=cv2.INTER_AREA).astype(np.int16)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://localhost:8100/stream.mjpg")
    parser.add_argument("--out", default="data/training/frames")
    parser.add_argument("--interval", type=float, default=1.5,
                        help="minimum seconds between motion-triggered saves")
    parser.add_argument("--idle", type=float, default=30.0,
                        help="save a heartbeat frame at least this often")
    parser.add_argument("--diff", type=float, default=4.0,
                        help="mean abs thumbnail difference to count as motion")
    parser.add_argument("--max", type=int, default=3000,
                        help="stop after saving this many frames")
    parser.add_argument("--duration-hours", type=float, default=6.0)
    parser.add_argument("--min-free-mb", type=float, default=2000.0)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    stop = [False]

    def _handle(_sig, _frame):
        stop[0] = True

    signal.signal(signal.SIGTERM, _handle)
    signal.signal(signal.SIGINT, _handle)

    deadline = time.time() + args.duration_hours * 3600.0
    saved = 0
    last_thumb: np.ndarray | None = None
    last_save = 0.0
    last_log = 0.0
    seen = 0

    LOGGER.info("collecting from %s -> %s (interval=%.1fs idle=%.0fs diff=%.1f max=%d)",
                args.url, out, args.interval, args.idle, args.diff, args.max)

    for jpeg in _iter_mjpeg(args.url, stop):
        if stop[0] or time.time() >= deadline or saved >= args.max:
            break
        seen += 1
        thumb = _thumbnail(jpeg)
        if thumb is None:
            continue
        now = time.time()
        diff = float(np.abs(thumb - last_thumb).mean()) if last_thumb is not None else 999.0
        since_save = now - last_save

        motion = diff >= args.diff and since_save >= args.interval
        heartbeat = since_save >= args.idle
        if not (motion or heartbeat):
            if now - last_log > 60:
                LOGGER.info("seen=%d saved=%d last_diff=%.2f idle=%.0fs",
                            seen, saved, diff, since_save)
                last_log = now
            continue

        # Disk guard
        free_mb = shutil.disk_usage(out).free / 1e6
        if free_mb < args.min_free_mb:
            LOGGER.error("low disk space (%.0f MB free); stopping", free_mb)
            break

        name = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3] + ".jpg"
        (out / name).write_bytes(jpeg)
        saved += 1
        last_thumb = thumb
        last_save = now
        LOGGER.info("saved %s (diff=%.1f, %s, seen=%d)",
                    name, diff, "motion" if motion else "heartbeat", seen)
        last_log = now

    LOGGER.info("done: seen=%d saved=%d", seen, saved)
    return 0


if __name__ == "__main__":
    sys.exit(main())
