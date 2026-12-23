"""Long-running monitoring service: RTSP capture → YOLO cat detection → web UI."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .camera.rtsp import RtspCamera
from .config import Settings, settings
from .counting import CatCounter, CountEvent
from .detection.yolo import DetectionResult, YoloDetector
from .notifier import Notifier, build_notifier
from .settings_store import SettingsStore
from .storage.db import Database
from .storage.detections import DetectionStore
from .telemetry import Telemetry
from .tracking import MultiTrackTracker, TrackedDetection, TrackerParams

LOGGER = logging.getLogger(__name__)


class MonitorService:
    def __init__(self, cfg: Optional[Settings] = None) -> None:
        self._cfg = cfg or settings
        self._db = Database(self._cfg.storage.db_path)
        self._settings = SettingsStore(self._db, self._cfg.runtime_defaults())
        self._detections = DetectionStore(
            self._db,
            self._cfg.storage.detection_base,
            self._cfg.recording.clip_base,
        )
        self._detector = YoloDetector(self._cfg.yolo)
        self._camera = RtspCamera(
            self._cfg.camera,
            self._cfg.recording.clip_width,
            self._cfg.recording.clip_height,
        )
        self._counter = CatCounter(
            window_sec=self._cfg.counting.window_sec,
            stable_sec=self._cfg.counting.stable_sec,
        )
        self._notifier: Notifier = build_notifier(self._cfg.notification)
        self._tracker = MultiTrackTracker(
            TrackerParams(
                confirm_hits=self._cfg.tracking.confirm_hits,
                confirm_window=self._cfg.tracking.confirm_window,
                tentative_max_age_sec=self._cfg.tracking.tentative_max_age_sec,
                coast_sec=self._cfg.tracking.coast_sec,
                damping_tau_sec=self._cfg.tracking.damping_tau_sec,
                gate_mahalanobis_sq=self._cfg.tracking.gate_mahalanobis_sq,
                gate_iou_min=self._cfg.tracking.gate_iou_min,
                max_dt_sec=self._cfg.tracking.max_dt_sec,
            )
        )
        self._telemetry = Telemetry()
        self._thread: Optional[threading.Thread] = None
        self._sweep_thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._status_lock = threading.Lock()
        self._status: dict[str, object] = {
            "cat_present": False,
            "cat_count": 0,
            "confidence": 0.0,
            "fps": 0.0,
            "inference_ms": 0.0,
            "recording_state": "monitoring",
            "model_loaded": False,
            "camera_connected": False,
            "camera_fps": 0.0,
            "camera_reconnects": 0,
            "last_clip": None,
            "last_updated": None,
            "version": self._cfg.version,
        }

        self._fps_window: deque[float] = deque(maxlen=30)
        self._latest_jpeg: Optional[bytes] = None
        self._last_live_encode = 0.0
        self._last_frame_ts = 0.0
        self._last_detection_ts = 0.0
        self._last_target_ts = 0.0
        self._last_target_conf = 0.0
        self._last_seen_count = 0
        self._is_recording = False

    # -- public API ------------------------------------------------------------
    @property
    def settings_store(self) -> SettingsStore:
        return self._settings

    @property
    def detections(self) -> DetectionStore:
        return self._detections

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        LOGGER.info("starting catcam monitor service")
        self._sweep_disk()
        self._camera.start()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="monitor-loop", daemon=True)
        self._thread.start()
        self._sweep_thread = threading.Thread(
            target=self._sweep_loop, name="disk-sweep", daemon=True
        )
        self._sweep_thread.start()
        self._telemetry.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5)
        if self._sweep_thread and self._sweep_thread.is_alive():
            self._sweep_thread.join(timeout=5)
        self._telemetry.stop()
        self._camera.stop()
        self._db.close()

    def latest_frame_bytes(self) -> Optional[bytes]:
        return self._latest_jpeg

    def status_snapshot(self) -> dict[str, object]:
        with self._status_lock:
            snapshot = dict(self._status)
        holdoff = float(self._settings.get("holdoff", 30))
        remaining = 0.0
        if self._last_detection_ts:
            remaining = max(0.0, holdoff - (time.time() - self._last_detection_ts))
        snapshot["holdoff"] = holdoff
        snapshot["holdoff_remaining"] = round(remaining, 1)
        snapshot["holdoff_active"] = remaining > 0
        snapshot["detection_count"] = self._detections.count()
        snapshot["tracking_enabled"] = bool(
            self._settings.get("tracking_enabled", True)
        )
        snapshot["track_count"] = len(self._tracker.confirmed_tracks())
        camera = self._camera.status()
        snapshot["camera_connected"] = camera["connected"]
        snapshot["camera_fps"] = camera["fps"]
        snapshot["camera_reconnects"] = camera["reconnects"]
        snapshot["camera_last_error"] = camera["last_error"]
        snapshot["telemetry"] = self._telemetry.snapshot()
        return snapshot

    # -- main loop ---------------------------------------------------------------
    def _run(self) -> None:
        """Consume the latest captured frame, run detection, publish JPEGs."""
        LOGGER.info("monitor loop started")
        while not self._stop.is_set():
            frame = self._camera.latest_frame()
            if frame is None:
                self._stop.wait(0.2)
                continue
            ts, image = frame
            if ts == self._last_frame_ts:
                # No new frame yet; inference is running faster than capture.
                self._stop.wait(0.005)
                continue
            self._last_frame_ts = ts

            self._fps_window.append(time.time())

            confidence = float(self._settings.get("detection_confidence", 0.4))
            try:
                detection = self._detector.detect(image, confidence=confidence)
            except Exception:
                LOGGER.error("detection failed", exc_info=True)
                self._status_update({"model_loaded": False})
                self._stop.wait(1.0)
                continue

            try:
                annotated, tracked = self._process_tracking(ts, image, detection)
                self._maybe_encode_live(annotated)
                self._handle_detection(ts, detection, tracked, annotated)
            except Exception:
                # A single bad frame (e.g. a transient SQLite error while
                # saving a detection) must not kill the monitor loop.
                LOGGER.error("frame handling failed", exc_info=True)
                self._stop.wait(1.0)
                continue

    def _tracking_params(self) -> TrackerParams:
        s = self._settings.get
        return TrackerParams(
            confirm_hits=int(s("tracking_confirm_hits", self._cfg.tracking.confirm_hits)),
            confirm_window=int(s("tracking_confirm_window", self._cfg.tracking.confirm_window)),
            tentative_max_age_sec=float(s("tracking_tentative_age_sec", self._cfg.tracking.tentative_max_age_sec)),
            coast_sec=float(s("tracking_coast_sec", self._cfg.tracking.coast_sec)),
            damping_tau_sec=float(s("tracking_damping_tau_sec", self._cfg.tracking.damping_tau_sec)),
            gate_mahalanobis_sq=float(s("tracking_gate_mahalanobis_sq", self._cfg.tracking.gate_mahalanobis_sq)),
            gate_iou_min=float(s("tracking_gate_iou_min", self._cfg.tracking.gate_iou_min)),
            max_dt_sec=self._cfg.tracking.max_dt_sec,
        )

    def _process_tracking(
        self, timestamp: float, image: np.ndarray, detection: DetectionResult
    ) -> tuple[np.ndarray, Optional[list[TrackedDetection]]]:
        """Run the Kalman tracker. Returns (annotated frame, tracked or None).

        ``None`` means tracking is off and raw YOLO detections should be
        used as before. Otherwise only confirmed tracks are returned, so
        single-frame false positives never count or trigger clips.
        """
        if not bool(self._settings.get("tracking_enabled", True)):
            self._tracker.reset()
            return detection.annotated_frame, None
        tracked = self._tracker.update(
            detection.detections, timestamp, params=self._tracking_params()
        )
        return self._annotate_tracked(image, tracked), tracked

    @staticmethod
    def _annotate_tracked(
        frame: np.ndarray, tracked: list[TrackedDetection]
    ) -> np.ndarray:
        annotated = frame.copy()
        for t in tracked:
            x1, y1, x2, y2 = (int(round(v)) for v in t.bbox_xyxy)
            color = (0, 200, 255) if t.coasting else (80, 220, 100)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2 if t.coasting else 3)
            text = f"{t.label} {t.confidence:.2f} #{t.track_id}"
            if t.coasting:
                text += " (coast)"
            (tw, th), baseline = cv2.getTextSize(
                text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            top = max(y1 - th - baseline - 6, 0)
            cv2.rectangle(
                annotated, (x1, top), (x1 + tw + 6, top + th + baseline + 4), color, -1
            )
            cv2.putText(
                annotated, text, (x1 + 3, top + th + 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2,
            )
        return annotated

    def _handle_detection(
        self,
        timestamp: float,
        detection: DetectionResult,
        tracked: Optional[list[TrackedDetection]] = None,
        annotated: Optional[np.ndarray] = None,
    ) -> None:
        if tracked is None:
            target_conf = max((d.confidence for d in detection.detections), default=0.0)
            raw_count = len(detection.detections)
            target_present = detection.target_present
            labels = detection.labels
            annotated_frame = detection.annotated_frame
        else:
            target_conf = max((t.confidence for t in tracked), default=0.0)
            raw_count = len(tracked)
            target_present = bool(tracked)
            labels = [t.label for t in tracked]
            annotated_frame = annotated if annotated is not None else detection.annotated_frame

        # Presence hysteresis: once a cat has been detected, keep reporting
        # "cat present" for `hold_sec` after the last detection so a brief
        # detection dropout (mesh, shading, occlusion) doesn't make the UI
        # flash CLEAR.
        hold_sec = max(float(self._cfg.counting.hold_sec), 0.0)
        if target_present:
            self._last_target_ts = timestamp
            self._last_target_conf = target_conf
            self._last_seen_count = raw_count
        in_hold = (
            hold_sec > 0
            and self._last_target_ts > 0
            and (timestamp - self._last_target_ts) < hold_sec
        )
        cat_visible = target_present or in_hold
        shown_conf = (
            target_conf
            if target_present
            else (self._last_target_conf if in_hold else 0.0)
        )

        holdoff = float(self._settings.get("holdoff", 30))
        in_holdoff = (
            self._last_detection_ts > 0
            and (time.time() - self._last_detection_ts) < holdoff
        )

        self._status_update({
            "cat_present": cat_visible,
            "confidence": round(shown_conf, 3),
            "fps": self._compute_fps(),
            "inference_ms": detection.inference_time_ms,
            "model_loaded": self._detector.model_loaded,
            "last_updated": timestamp,
        })

        # Cat count tracking — runs every frame, independent of clip
        # recording and hold-off, so departures are always reported.
        # While inside the hysteresis window, a zero-detection frame feeds
        # the last known count instead of 0, so the count (and its
        # decrease notifications) only changes after `hold_sec` of absence.
        feed_count = raw_count
        if raw_count == 0 and in_hold:
            feed_count = max(1, self._last_seen_count, self._counter.count or 0)
        count_event = self._counter.update(feed_count, timestamp)
        self._status_update({"cat_count": self._counter.count or 0})
        if count_event is not None:
            self._handle_count_event(count_event)

        if not target_present or self._is_recording or in_holdoff:
            state = (
                "saving" if self._is_recording else ("cooldown" if in_holdoff else "monitoring")
            )
            self._status_update({"recording_state": state})
            return

        # Confirmed cat → snapshot + clip, then hold off.
        recording_length = float(self._settings.get("recording_length", 15))
        snapshot_jpeg = self._encode_jpeg(annotated_frame, quality=88)
        row = None
        if snapshot_jpeg is not None:
            row = self._detections.save_snapshot(
                snapshot_jpeg, target_conf, labels, timestamp
            )
        detection_id = row["id"] if row else None

        self._last_detection_ts = time.time()
        LOGGER.info(
            "cat detected (conf=%.2f) → snapshot + %.0fs clip",
            target_conf, recording_length,
        )

        # Only latch "recording" once a clip writer actually started: with no
        # detection row (snapshot failed) or a refused clip start there will
        # never be a _clip_done callback to reset the flag, and the service
        # would be stuck in "saving" forever.
        recording_started = False
        if detection_id is not None:
            self._is_recording = True
            clip_path = (
                self._cfg.recording.clip_base / f"clip_{detection_id}_{int(timestamp)}.mp4"
            )
            recording_started = self._camera.record_clip(
                clip_path,
                recording_length,
                self._cfg.recording.clip_fps,
                on_done=lambda result, frames: self._clip_done(
                    detection_id, result, frames
                ),
            )
            if not recording_started:
                self._is_recording = False

        self._status_update({
            "recording_state": "saving" if recording_started else "cooldown",
            "detection_id": detection_id,
        })

    def _clip_done(
        self, detection_id: Optional[int], clip_path: Optional[Path], frames_written: int
    ) -> None:
        try:
            if clip_path is not None and detection_id is not None:
                fps = max(int(self._cfg.recording.clip_fps), 1)
                duration = frames_written / fps
                self._detections.attach_clip(detection_id, clip_path, duration)
                self._status_update({
                    "recording_state": "cooldown",
                    "last_clip": {
                        "name": clip_path.name,
                        "timestamp": time.time(),
                    },
                })
            else:
                self._status_update({"recording_state": "cooldown"})
        except Exception:
            LOGGER.error("clip finalisation failed", exc_info=True)
        finally:
            self._is_recording = False

    def _handle_count_event(self, event: CountEvent) -> None:
        """Notify when the smoothed cat count changes (decrements by default)."""
        if not event.is_decrease and not self._cfg.counting.notify_increases:
            LOGGER.info(
                "cat count increased %s → %s (no notification)",
                event.previous, event.current,
            )
            return

        when = datetime.fromtimestamp(event.timestamp).strftime("%H:%M:%S")
        if event.all_left:
            title = "Cat left the field of view"
            message = f"All cats left — count went from {event.previous} to 0 at {when}."
        elif event.is_decrease:
            title = "Cat count decreased"
            message = (
                f"Cat count went from {event.previous} to {event.current} "
                f"(−{abs(event.delta)}) at {when}."
            )
        else:
            title = "Cat count increased"
            message = (
                f"Cat count went from {event.previous} to {event.current} "
                f"(+{event.delta}) at {when}."
            )

        LOGGER.info("count event: %s → %s", event.previous, event.current)
        self._notifier.send(
            title,
            message,
            event="cat_count_changed",
            **{
                "from": event.previous,
                "to": event.current,
                "camera": self._cfg.camera.host,
                "timestamp": event.timestamp,
                "iso_time": datetime.fromtimestamp(event.timestamp).isoformat(
                    timespec="seconds"
                ),
            },
        )

    # -- encoding ------------------------------------------------------------------
    def _maybe_encode_live(self, frame: np.ndarray) -> None:
        live_fps = max(float(self._settings.get("live_fps", 12)), 1.0)
        min_interval = 1.0 / live_fps
        now = time.time()
        if now - self._last_live_encode < min_interval:
            return
        self._last_live_encode = now
        jpeg = self._encode_jpeg(
            frame,
            target_w=int(self._settings.get("live_width", 960)),
            target_h=int(self._settings.get("live_height", 540)),
            quality=int(self._settings.get("jpeg_quality", 75)),
        )
        if jpeg is not None:
            self._latest_jpeg = jpeg

    @staticmethod
    def _encode_jpeg(
        frame: np.ndarray,
        target_w: Optional[int] = None,
        target_h: Optional[int] = None,
        quality: int = 85,
    ) -> Optional[bytes]:
        h, w = frame.shape[:2]
        if target_w and target_h and (w, h) != (target_w, target_h):
            interp = cv2.INTER_AREA if target_w < w else cv2.INTER_LINEAR
            frame = cv2.resize(frame, (target_w, target_h), interpolation=interp)
        ok, buf = cv2.imencode(
            ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
        )
        return buf.tobytes() if ok else None

    # -- stats -----------------------------------------------------------------------
    def _status_update(self, payload: dict[str, object]) -> None:
        with self._status_lock:
            self._status.update(payload)

    def _compute_fps(self) -> float:
        now = time.time()
        while self._fps_window and now - self._fps_window[0] > 10.0:
            self._fps_window.popleft()
        if len(self._fps_window) < 2:
            return 0.0
        elapsed = self._fps_window[-1] - self._fps_window[0]
        frames = len(self._fps_window)
        return round((frames - 1) / elapsed, 2) if elapsed > 0 else 0.0

    # -- retention ----------------------------------------------------------------------
    def _sweep_loop(self) -> None:
        interval = max(int(self._cfg.storage.sweep_interval_sec), 10)
        while not self._stop.is_set():
            self._stop.wait(timeout=interval)
            if self._stop.is_set():
                break
            try:
                self._sweep_disk()
            except Exception:
                LOGGER.error("disk sweep failed", exc_info=True)

    def _sweep_disk(self) -> None:
        self._detections.prune_for_disk(
            threshold_percent=self._cfg.storage.disk_free_percent_threshold,
            target_percent=self._cfg.storage.disk_free_percent_target,
        )


__all__ = ["MonitorService"]