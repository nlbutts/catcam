"""RTSP capture thread with auto-reconnect, a pre-trigger ring buffer and
ffmpeg-backed clip recording."""

from __future__ import annotations

import logging
import os
import queue
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from ..config import CameraSettings

LOGGER = logging.getLogger(__name__)

ClipDoneCallback = Callable[[Optional[Path], int], None]


class RtspCamera:
    """Grabs frames from an RTSP source in a background thread.

    * Keeps the latest full-resolution frame for display/detection.
    * Maintains a JPEG ring buffer at clip resolution for pre-trigger footage.
    * Spawns ffmpeg clip writers on demand (pre-trigger + live footage).
    """

    def __init__(self, cfg: CameraSettings, clip_width: int, clip_height: int) -> None:
        self._cfg = cfg
        self._clip_size = (int(clip_width), int(clip_height))
        self._jpeg_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(cfg.buffer_jpeg_quality)]

        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._latest: Optional[tuple[float, np.ndarray]] = None
        self._latest_lock = threading.Lock()

        self._ring: deque[tuple[float, bytes]] = deque()
        self._ring_lock = threading.Lock()

        self._subscribers: list[queue.Queue] = []
        self._subs_lock = threading.Lock()

        self._recording = False
        self._recording_lock = threading.Lock()

        self._connected = False
        self._reconnects = 0
        self._last_error: Optional[str] = None
        self._fps_window: deque[float] = deque(maxlen=60)

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="rtsp-capture", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=10)

    # -- accessors ---------------------------------------------------------
    def latest_frame(self) -> Optional[tuple[float, np.ndarray]]:
        """Return ``(timestamp, bgr_frame)`` of the most recent captured frame."""
        with self._latest_lock:
            return self._latest

    def status(self) -> dict[str, object]:
        return {
            "connected": self._connected,
            "fps": self._compute_fps(),
            "reconnects": self._reconnects,
            "recording": self._recording,
            "last_error": self._last_error,
        }

    def record_clip(
        self,
        out_path: Path,
        duration_s: float,
        fps: int,
        on_done: Optional[ClipDoneCallback] = None,
    ) -> bool:
        """Start writing a clip: pre-trigger footage plus ``duration_s`` of live video.

        ``on_done`` is called from the writer thread with the finished path
        (or ``None`` on failure) and the number of frames written.
        """
        with self._recording_lock:
            if self._recording:
                LOGGER.warning("clip recording already in progress; skipping")
                return False
            self._recording = True

        with self._ring_lock:
            pre_trigger = list(self._ring)

        feed: queue.Queue = queue.Queue(maxsize=max(int(fps * duration_s), fps) + fps)
        with self._subs_lock:
            self._subscribers.append(feed)

        threading.Thread(
            target=self._write_clip,
            args=(out_path, duration_s, fps, pre_trigger, feed, on_done),
            name="clip-writer",
            daemon=True,
        ).start()
        return True

    # -- capture loop --------------------------------------------------------
    def _run(self) -> None:
        while not self._stop.is_set():
            cap = self._open()
            if cap is None:
                if self._stop.wait(self._cfg.reconnect_delay_seconds):
                    break
                continue

            fails = 0
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    fails += 1
                    self._last_error = "frame read failed"
                    if fails >= 15:
                        break
                    self._stop.wait(0.05)
                    continue
                fails = 0
                self._process(frame)

            self._connected = False
            self._notify_subscribers(None)
            cap.release()
            if not self._stop.is_set():
                self._reconnects += 1
                LOGGER.warning(
                    "RTSP disconnected; reconnecting in %.1fs",
                    self._cfg.reconnect_delay_seconds,
                )
                self._stop.wait(self._cfg.reconnect_delay_seconds)

    def _open(self) -> Optional[cv2.VideoCapture]:
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
            f"rtsp_transport;{self._cfg.transport}"
        )
        try:
            cap = cv2.VideoCapture(self._cfg.rtsp_url, cv2.CAP_FFMPEG)
        except Exception:
            LOGGER.error("VideoCapture failed to open stream", exc_info=True)
            return None
        if not cap.isOpened():
            self._last_error = "could not open RTSP stream"
            LOGGER.warning("%s", self._last_error)
            cap.release()
            return None
        self._connected = True
        self._last_error = None
        LOGGER.info(
            "RTSP stream connected: %s:%s%s",
            self._cfg.host,
            self._cfg.port,
            self._cfg.stream_path,
        )
        return cap

    def _process(self, frame: np.ndarray) -> None:
        ts = time.time()
        self._fps_window.append(ts)

        with self._latest_lock:
            self._latest = (ts, frame)

        # Ring-buffer and subscriber copies at clip resolution, JPEG-compressed.
        height, width = frame.shape[:2]
        if (width, height) != self._clip_size:
            small = cv2.resize(frame, self._clip_size, interpolation=cv2.INTER_AREA)
        else:
            small = frame
        ok, buf = cv2.imencode(".jpg", small, self._jpeg_params)
        if not ok:
            return
        jpeg = buf.tobytes()

        with self._ring_lock:
            self._ring.append((ts, jpeg))
            cutoff = ts - self._cfg.pre_trigger_seconds
            while self._ring and self._ring[0][0] < cutoff:
                self._ring.popleft()

        self._notify_subscribers((ts, jpeg))

    def _notify_subscribers(self, item: object) -> None:
        with self._subs_lock:
            feeds = list(self._subscribers)
        for feed in feeds:
            try:
                feed.put_nowait(item)
            except queue.Full:
                pass  # slow writer; drop rather than stall the capture loop

    # -- clip writer ---------------------------------------------------------
    def _write_clip(
        self,
        out_path: Path,
        duration_s: float,
        fps: int,
        pre_trigger: list[tuple[float, bytes]],
        feed: queue.Queue,
        on_done: Optional[ClipDoneCallback],
    ) -> None:
        width, height = self._clip_size
        # Clip length is content-based (frames), not wall-clock: cameras may
        # deliver frames in bursts, and ffmpeg timestamps the output at a
        # constant fps regardless of arrival time.
        target_frames = max(int(duration_s * fps), 1)
        if len(pre_trigger) > target_frames:
            pre_trigger = pre_trigger[-target_frames:]

        proc: Optional[subprocess.Popen] = None
        frames_written = 0
        result: Optional[Path] = None
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            cmd = [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "rawvideo", "-pix_fmt", "bgr24",
                "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
                "-an",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(out_path),
            ]
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if proc.stdin is None:
                raise RuntimeError("failed to open ffmpeg stdin pipe")

            def emit(jpeg: bytes) -> None:
                nonlocal frames_written
                frame = cv2.imdecode(
                    np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR
                )
                if frame is None:
                    return
                proc.stdin.write(frame.tobytes())
                frames_written += 1

            # Write the pre-trigger footage first, then keep pulling live
            # frames until we reach the target frame count. Counting frames
            # (rather than wall-clock time) keeps the clip duration correct
            # even if the camera delivers frames in bursts.
            for _, jpeg in pre_trigger:
                if frames_written >= target_frames:
                    break
                emit(jpeg)

            hard_deadline = time.time() + duration_s + 10.0
            while frames_written < target_frames and not self._stop.is_set():
                if time.time() > hard_deadline:
                    LOGGER.warning("clip writer hit hard deadline; finalising early")
                    break
                try:
                    item = feed.get(timeout=0.5)
                except queue.Empty:
                    continue
                if item is None:  # stream died mid-clip
                    LOGGER.warning("camera stream ended during clip recording")
                    break
                emit(item[1])

            proc.stdin.close()
            proc.wait(timeout=15)
            if proc.returncode == 0 and out_path.exists() and out_path.stat().st_size > 0:
                LOGGER.info("clip saved: %s (%d frames)", out_path.name, frames_written)
                result = out_path
            else:
                LOGGER.error("clip recording failed (rc=%s)", proc.returncode)
                out_path.unlink(missing_ok=True)
        except Exception:
            LOGGER.error("clip writer crashed", exc_info=True)
            if proc is not None and proc.poll() is None:
                proc.kill()
            # Never leave a partial/orphan clip behind: nothing references
            # it in the DB, so the disk sweep would never remove it.
            out_path.unlink(missing_ok=True)
            result = None
        finally:
            with self._subs_lock:
                try:
                    self._subscribers.remove(feed)
                except ValueError:
                    pass
            with self._recording_lock:
                self._recording = False

        if on_done is not None:
            try:
                on_done(result, frames_written)
            except Exception:
                LOGGER.error("clip done callback failed", exc_info=True)

    # -- stats -----------------------------------------------------------------
    def _compute_fps(self) -> float:
        now = time.time()
        while self._fps_window and now - self._fps_window[0] > 5.0:
            self._fps_window.popleft()
        if len(self._fps_window) < 2:
            return 0.0
        elapsed = self._fps_window[-1] - self._fps_window[0]
        return round((len(self._fps_window) - 1) / elapsed, 2) if elapsed > 0 else 0.0