"""Kalman multi-object tracking for cat detections.

A constant-velocity Kalman filter per track, with:

* prediction during missed detections (the track drifts along its last
  velocity while its covariance grows),
* velocity damping while coasting so a stationary cat does not run away,
* track confirmation so single-frame false positives never count, and
* a coast limit after which a confirmed track is dropped.

Only *confirmed* tracks are returned to callers. Tentative tracks are
tracked internally so a real cat seen weakly for a few frames can be
promoted, but they never drive counts, presence or clip triggers.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from .detection.yolo import Detection

# Process-noise scale for the constant-velocity model (px/s^2).
_ACCEL_STD = 30.0
# Initial covariance: position std (px) and velocity std (px/s).
_POS_STD0 = 10.0
_VEL_STD0 = 50.0


@dataclass(slots=True)
class TrackerParams:
    confirm_hits: int = 3
    confirm_window: int = 5  # frames; hits must fall in this many recent frames
    tentative_max_age_sec: float = 0.5
    coast_sec: float = 2.0
    damping_tau_sec: float = 1.0
    gate_mahalanobis_sq: float = 9.21  # 99% for 4 DOF
    gate_iou_min: float = 0.1
    max_dt_sec: float = 0.5


@dataclass(slots=True)
class TrackedDetection:
    track_id: int
    label: str
    confidence: float
    bbox_xyxy: list[float]
    coasting: bool
    state: str  # "confirmed" or "tentative"

    @property
    def is_confirmed(self) -> bool:
        return self.state == "confirmed"


def _xyxy_to_cxcywh(bbox: Sequence[float]) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = (float(v) for v in bbox)
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1


def _cxcywh_to_xyxy(cx: float, cy: float, w: float, h: float) -> list[float]:
    return [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0]


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = (float(v) for v in a)
    bx1, by1, bx2, by2 = (float(v) for v in b)
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _transition(dt: float) -> np.ndarray:
    f = np.eye(8)
    for dim in range(4):
        f[dim, 4 + dim] = dt
    return f


def _process_noise(dt: float) -> np.ndarray:
    q = np.zeros((8, 8))
    if dt <= 0:
        return q
    for dim in range(4):
        pos, vel = dim, 4 + dim
        q[pos, pos] = (_ACCEL_STD**2) * dt**4 / 4.0
        q[vel, vel] = (_ACCEL_STD**2) * dt**2
        q[pos, vel] = q[vel, pos] = (_ACCEL_STD**2) * dt**3 / 2.0
    return q


def _initial_covariance() -> np.ndarray:
    p = np.zeros((8, 8))
    for dim in range(4):
        p[dim, dim] = _POS_STD0**2
        p[4 + dim, 4 + dim] = _VEL_STD0**2
    return p


class _Track:
    __slots__ = (
        "track_id", "label", "x", "P", "last_conf", "last_update_ts",
        "last_predict_ts", "hit_frames", "confirmed", "coasting",
    )

    def __init__(self, track_id: int, detection: Detection, ts: float, frame_idx: int):
        cx, cy, w, h = _xyxy_to_cxcywh(detection.bbox_xyxy)
        self.track_id = track_id
        self.label = detection.label
        self.x = np.array([cx, cy, w, h, 0.0, 0.0, 0.0, 0.0], dtype=float)
        self.P = _initial_covariance()
        self.last_conf = float(detection.confidence)
        self.last_update_ts = ts
        self.last_predict_ts = ts
        self.hit_frames: deque[int] = deque([frame_idx])
        self.confirmed = False
        self.coasting = False

    def predicted_bbox(self) -> list[float]:
        return _cxcywh_to_xyxy(*self.x[:4])

    def record_hit(self, frame_idx: int, params: TrackerParams) -> None:
        self.hit_frames.append(frame_idx)
        cutoff = frame_idx - params.confirm_window + 1
        while self.hit_frames and self.hit_frames[0] < cutoff:
            self.hit_frames.popleft()
        if len(self.hit_frames) >= params.confirm_hits:
            self.confirmed = True

    def predict(self, ts: float, params: TrackerParams) -> None:
        dt = min(max(ts - self.last_predict_ts, 0.0), params.max_dt_sec)
        if dt <= 0.0:
            return
        f = _transition(dt)
        self.x = f @ self.x
        self.P = f @ self.P @ f.T + _process_noise(dt)
        # Damp velocity while coasting so a stationary cat stays put and a
        # moving cat eases off instead of drifting away indefinitely.
        if self.coasting and params.damping_tau_sec > 0:
            decay = math.exp(-dt / params.damping_tau_sec)
            self.x[4:] *= decay
        self.last_predict_ts = ts

    def update(self, detection: Detection, ts: float, frame_idx: int,
               params: TrackerParams) -> None:
        cx, cy, w, h = _xyxy_to_cxcywh(detection.bbox_xyxy)
        z = np.array([cx, cy, w, h], dtype=float)
        scale = max(0.6, 1.4 - 0.8 * float(detection.confidence))
        size = max(w, h)
        sigma_c = max(5.0, 0.04 * size) * scale
        sigma_s = max(4.0, 0.04 * size) * scale
        r = np.diag([sigma_c**2, sigma_c**2, sigma_s**2, sigma_s**2])
        hmat = np.zeros((4, 8))
        hmat[:4, :4] = np.eye(4)
        innovation = z - hmat @ self.x
        s = hmat @ self.P @ hmat.T + r
        try:
            gain = self.P @ hmat.T @ np.linalg.inv(s)
        except np.linalg.LinAlgError:
            gain = self.P @ hmat.T @ np.linalg.pinv(s)
        self.x = self.x + gain @ innovation
        self.P = (np.eye(8) - gain @ hmat) @ self.P
        self.last_conf = float(detection.confidence)
        self.last_update_ts = ts
        self.coasting = False
        self.record_hit(frame_idx, params)

    def mahalanobis_sq(self, detection: Detection) -> float:
        cx, cy, w, h = _xyxy_to_cxcywh(detection.bbox_xyxy)
        z = np.array([cx, cy, w, h], dtype=float)
        hmat = np.zeros((4, 8))
        hmat[:4, :4] = np.eye(4)
        innovation = z - hmat @ self.x
        s = hmat @ self.P @ hmat.T + np.diag([25.0, 25.0, 16.0, 16.0])
        try:
            return float(innovation @ np.linalg.inv(s) @ innovation)
        except np.linalg.LinAlgError:
            return float(innovation @ np.linalg.pinv(s) @ innovation)

    def to_output(self) -> TrackedDetection:
        return TrackedDetection(
            track_id=self.track_id,
            label=self.label,
            confidence=self.last_conf,
            bbox_xyxy=self.predicted_bbox(),
            coasting=self.coasting,
            state="confirmed" if self.confirmed else "tentative",
        )


class MultiTrackTracker:
    """Constant-velocity Kalman tracker over YOLO cat detections."""

    def __init__(self, params: Optional[TrackerParams] = None) -> None:
        self.params = params or TrackerParams()
        self._tracks: list[_Track] = []
        self._next_id = 1
        self._frame_idx = 0

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1
        self._frame_idx = 0

    @property
    def track_count(self) -> int:
        return len(self._tracks)

    def update(
        self,
        detections: Sequence[Detection],
        timestamp: float,
        params: Optional[TrackerParams] = None,
    ) -> list[TrackedDetection]:
        """Feed one frame's detections; return confirmed tracks only."""
        if params is not None:
            self.params = params
        self._frame_idx += 1
        detections = list(detections)

        for track in self._tracks:
            track.predict(timestamp, self.params)

        # Greedy one-to-one association by gated cost.
        candidates: list[tuple[float, int, int]] = []
        for ti, track in enumerate(self._tracks):
            pred = track.predicted_bbox()
            for di, det in enumerate(detections):
                dist = track.mahalanobis_sq(det)
                if dist > self.params.gate_mahalanobis_sq:
                    continue
                if _iou(pred, det.bbox_xyxy) < self.params.gate_iou_min:
                    continue
                candidates.append((dist - 5.0 * _iou(pred, det.bbox_xyxy), ti, di))
        candidates.sort()
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        for _, ti, di in candidates:
            if ti in matched_tracks or di in matched_dets:
                continue
            matched_tracks.add(ti)
            matched_dets.add(di)
            self._tracks[ti].update(detections[di], timestamp, self._frame_idx,
                                    self.params)

        # Unmatched tracks coast; unmatched detections start new tracks.
        for ti, track in enumerate(self._tracks):
            if ti not in matched_tracks:
                track.coasting = True
        for di, det in enumerate(detections):
            if di in matched_dets:
                continue
            self._tracks.append(_Track(self._next_id, det, timestamp, self._frame_idx))
            self._next_id += 1

        # Expire tentative / confirmed tracks past their limits.
        kept: list[_Track] = []
        for track in self._tracks:
            age = timestamp - track.last_update_ts
            limit = (self.params.coast_sec if track.confirmed
                     else self.params.tentative_max_age_sec)
            if age <= limit:
                kept.append(track)
        self._tracks = kept

        return [t.to_output() for t in self._tracks if t.confirmed]

    def all_tracks(self) -> list[TrackedDetection]:
        return [t.to_output() for t in self._tracks]

    def confirmed_tracks(self) -> list[TrackedDetection]:
        return [t.to_output() for t in self._tracks if t.confirmed]
