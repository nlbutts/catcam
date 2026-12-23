"""Runtime settings persisted in SQLite and editable from the web UI."""

from __future__ import annotations

import json
import logging
import threading
from typing import Any

from .storage.db import Database

LOGGER = logging.getLogger(__name__)

# Inclusive bounds for the numeric runtime settings.
_LIMITS: dict[str, tuple[float, float]] = {
    "detection_confidence": (0.05, 0.95),
    "recording_length": (5.0, 300.0),
    "holdoff": (0.0, 3600.0),
    "live_width": (160, 3840),
    "live_height": (120, 2160),
    "jpeg_quality": (10, 95),
    "live_fps": (1, 30),
    "tracking_confirm_hits": (1, 10),
    "tracking_confirm_window": (2, 30),
    "tracking_tentative_age_sec": (0.1, 2.0),
    "tracking_coast_sec": (0.5, 10.0),
    "tracking_damping_tau_sec": (0.3, 5.0),
    "tracking_gate_mahalanobis_sq": (1.0, 50.0),
    "tracking_gate_iou_min": (0.0, 0.5),
}


def _coerce(raw: Any, template: Any) -> Any:
    if isinstance(template, bool):
        return bool(raw)
    if isinstance(template, int) and not isinstance(template, bool):
        return int(float(raw))
    if isinstance(template, float):
        return float(raw)
    return str(raw)


class SettingsStore:
    def __init__(self, db: Database, defaults: dict[str, Any]) -> None:
        self._db = db
        self._defaults = dict(defaults)
        self._lock = threading.Lock()
        self._values = dict(self._defaults)
        self._load()

    def _load(self) -> None:
        for row in self._db.query("SELECT key, value FROM settings"):
            key = row["key"]
            if key not in self._values:
                continue
            try:
                self._values[key] = _coerce(json.loads(row["value"]), self._values[key])
            except (ValueError, TypeError):
                LOGGER.warning("ignoring corrupt stored setting %r", key)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._values)

    def get(self, key: str, fallback: Any = None) -> Any:
        with self._lock:
            return self._values.get(key, fallback)

    def update(self, values: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            for key, raw in values.items():
                if key not in self._defaults:
                    raise KeyError(f"unknown setting: {key}")
                coerced = _coerce(raw, self._defaults[key])
                limits = _LIMITS.get(key)
                if limits is not None:
                    lo, hi = limits
                    coerced = max(lo, min(hi, coerced))
                self._values[key] = coerced
                self._db.execute(
                    "INSERT INTO settings (key, value) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (key, json.dumps(coerced)),
                )
            return dict(self._values)