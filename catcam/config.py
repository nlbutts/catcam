"""Typed application configuration loaded from config.yaml."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any
from urllib.parse import quote

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(slots=True)
class CameraSettings:
    host: str = "192.168.1.155"
    port: int = 554
    username: str = ""
    password: str = ""
    stream_path: str = "/stream1"
    transport: str = "tcp"
    pre_trigger_seconds: float = 5.0
    buffer_jpeg_quality: int = 90
    reconnect_delay_seconds: float = 3.0

    @property
    def rtsp_url(self) -> str:
        """RTSP URL with percent-encoded credentials.

        Overridable wholesale via ``CATCAM_RTSP_URL`` or per component via
        ``CATCAM_RTSP_USER`` / ``CATCAM_RTSP_PASSWORD``.
        """
        override = os.environ.get("CATCAM_RTSP_URL")
        if override:
            return override
        user = quote(os.environ.get("CATCAM_RTSP_USER", self.username), safe="")
        password = quote(os.environ.get("CATCAM_RTSP_PASSWORD", self.password), safe="")
        return f"rtsp://{user}:{password}@{self.host}:{self.port}{self.stream_path}"


@dataclass(slots=True)
class YoloSettings:
    model_path: str = "models/yolo26n.pt"
    target_labels: list[str] = field(default_factory=lambda: ["cat"])
    confidence_threshold: float = 0.40
    image_size: int = 640
    device: str = "cpu"


@dataclass(slots=True)
class RecordingSettings:
    clip_dir: str = "data/clips"
    clip_width: int = 1280
    clip_height: int = 720
    clip_fps: int = 15
    default_clip_seconds: float = 15.0

    @property
    def clip_base(self) -> Path:
        return (PROJECT_ROOT / self.clip_dir).resolve()


@dataclass(slots=True)
class StorageSettings:
    data_dir: str = "data"
    detection_dir: str = "data/detections"
    disk_free_percent_threshold: float = 5.0
    disk_free_percent_target: float = 5.0
    sweep_interval_sec: int = 300

    @property
    def db_path(self) -> Path:
        return (PROJECT_ROOT / self.data_dir / "catcam.db").resolve()

    @property
    def detection_base(self) -> Path:
        return (PROJECT_ROOT / self.detection_dir).resolve()


@dataclass(slots=True)
class RuntimeSettingsSeed:
    """Seed values for the runtime settings that are editable in the UI."""

    detection_confidence: float = 0.40
    recording_length: float = 15.0
    holdoff: float = 30.0
    live_width: int = 960
    live_height: int = 540
    jpeg_quality: int = 75
    live_fps: int = 12
    # Kalman cat tracking (editable in the Settings UI).
    tracking_enabled: bool = True
    tracking_confirm_hits: int = 3
    tracking_confirm_window: int = 5
    tracking_tentative_age_sec: float = 0.5
    tracking_coast_sec: float = 2.0
    tracking_damping_tau_sec: float = 1.0
    tracking_gate_mahalanobis_sq: float = 9.21
    tracking_gate_iou_min: float = 0.1


@dataclass(slots=True)
class TrackingSettings:
    """Kalman cat-tracking defaults (runtime values are editable in the UI)."""

    enabled: bool = True
    confirm_hits: int = 3
    confirm_window: int = 5
    tentative_max_age_sec: float = 0.5
    coast_sec: float = 2.0
    damping_tau_sec: float = 1.0
    gate_mahalanobis_sq: float = 9.21
    gate_iou_min: float = 0.1
    max_dt_sec: float = 0.5


@dataclass(slots=True)
class CountingSettings:
    """Cat counting / change-detection tuning."""

    window_sec: float = 3.0        # sliding window for the median count
    stable_sec: float = 2.0        # new count must persist this long to fire
    hold_sec: float = 10.0         # presence hysteresis: stay "in view" this long after last detection
    notify_increases: bool = False  # also notify when cats arrive


@dataclass(slots=True)
class NotificationSettings:
    """Notification backend. type: none | homeassistant."""

    type: str = "none"
    url: str = ""


@dataclass(slots=True)
class WebSettings:
    host: str = "0.0.0.0"
    port: int = 8100
    debug: bool = False


@dataclass(slots=True)
class Settings:
    camera: CameraSettings
    yolo: YoloSettings
    recording: RecordingSettings
    storage: StorageSettings
    counting: CountingSettings
    tracking: TrackingSettings
    notification: NotificationSettings
    runtime: RuntimeSettingsSeed
    web: WebSettings
    version: str = "1.0.10"

    def runtime_defaults(self) -> dict[str, Any]:
        r = self.runtime
        return {
            "detection_confidence": r.detection_confidence,
            "recording_length": r.recording_length,
            "holdoff": r.holdoff,
            "live_width": r.live_width,
            "live_height": r.live_height,
            "jpeg_quality": r.jpeg_quality,
            "live_fps": r.live_fps,
            "tracking_enabled": r.tracking_enabled,
            "tracking_confirm_hits": r.tracking_confirm_hits,
            "tracking_confirm_window": r.tracking_confirm_window,
            "tracking_tentative_age_sec": r.tracking_tentative_age_sec,
            "tracking_coast_sec": r.tracking_coast_sec,
            "tracking_damping_tau_sec": r.tracking_damping_tau_sec,
            "tracking_gate_mahalanobis_sq": r.tracking_gate_mahalanobis_sq,
            "tracking_gate_iou_min": r.tracking_gate_iou_min,
        }


def _build(cls: type, raw: dict[str, Any] | None):
    raw = raw or {}
    known = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in raw.items() if k in known})


def load_settings(path: Path | str | None = None) -> Settings:
    config_path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    raw: dict[str, Any] = {}
    if config_path.exists():
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    return Settings(
        camera=_build(CameraSettings, raw.get("camera")),
        yolo=_build(YoloSettings, raw.get("yolo")),
        recording=_build(RecordingSettings, raw.get("recording")),
        storage=_build(StorageSettings, raw.get("storage")),
        counting=_build(CountingSettings, raw.get("counting")),
        tracking=_build(TrackingSettings, raw.get("tracking")),
        notification=_build(NotificationSettings, raw.get("notification")),
        runtime=_build(RuntimeSettingsSeed, raw.get("settings")),
        web=_build(WebSettings, raw.get("web")),
        version=str(raw.get("version", "1.0.10")),
    )


settings = load_settings()