"""Detection event storage: annotated snapshots, clips and a SQLite log."""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Any, Optional

from .db import Database

LOGGER = logging.getLogger(__name__)


class DetectionStore:
    def __init__(self, db: Database, detection_dir: Path, clip_dir: Path) -> None:
        self._db = db
        self._detection_dir = detection_dir
        self._clip_dir = clip_dir
        self._detection_dir.mkdir(parents=True, exist_ok=True)
        self._clip_dir.mkdir(parents=True, exist_ok=True)

    # -- writing ----------------------------------------------------------
    def save_snapshot(
        self, jpeg: bytes, confidence: float, labels: list[str], timestamp: float
    ) -> Optional[dict[str, Any]]:
        """Insert a detection row and write its annotated snapshot. Returns the row."""
        row_id = self._db.execute(
            "INSERT INTO detections (timestamp, confidence, labels) VALUES (?, ?, ?)",
            (timestamp, confidence, json.dumps(labels)),
        )
        if not row_id:
            return None
        name = f"detection_{row_id}_{int(timestamp)}.jpg"
        try:
            (self._detection_dir / name).write_bytes(jpeg)
        except OSError:
            LOGGER.error("failed to write snapshot %s", name, exc_info=True)
        else:
            self._db.execute(
                "UPDATE detections SET image_path = ? WHERE id = ?", (name, row_id)
            )
        return {"id": row_id, "image_path": name}

    def attach_clip(self, detection_id: int, clip_path: Path, duration: float) -> None:
        self._db.execute(
            "UPDATE detections SET clip_path = ?, clip_duration = ? WHERE id = ?",
            (clip_path.name, round(duration, 2), detection_id),
        )

    # -- reading ----------------------------------------------------------
    def list_events(self, limit: int = 200) -> list[dict[str, Any]]:
        rows = self._db.query(
            "SELECT * FROM detections ORDER BY timestamp DESC LIMIT ?", (limit,)
        )
        return [self._to_event(row) for row in rows]

    def count(self) -> int:
        rows = self._db.query("SELECT COUNT(*) AS n FROM detections")
        return int(rows[0]["n"]) if rows else 0

    def _to_event(self, row: dict[str, Any]) -> dict[str, Any]:
        from datetime import datetime

        ts = float(row["timestamp"])
        return {
            "id": row["id"],
            "timestamp": ts,
            "time": datetime.fromtimestamp(ts).isoformat(timespec="seconds"),
            "confidence": round(float(row["confidence"] or 0.0), 3),
            "labels": json.loads(row["labels"] or "[]"),
            "image": f"/api/detections/{row['image_path']}" if row["image_path"] else None,
            "clip": f"/api/clips/{row['clip_path']}" if row["clip_path"] else None,
            "clip_duration": row["clip_duration"],
        }

    # -- retention ----------------------------------------------------------
    def prune_for_disk(
        self, threshold_percent: float, target_percent: float
    ) -> int:
        """Delete oldest events while free disk space is below the target."""

        def free_percent() -> float:
            usage = shutil.disk_usage(self._detection_dir)
            return usage.free / usage.total * 100.0

        if free_percent() >= threshold_percent:
            return 0

        removed = 0
        while free_percent() < target_percent:
            rows = self._db.query(
                "SELECT id, image_path, clip_path FROM detections "
                "ORDER BY timestamp ASC LIMIT 1"
            )
            if not rows:
                break
            row = rows[0]
            if row["image_path"]:
                (self._detection_dir / row["image_path"]).unlink(missing_ok=True)
            if row["clip_path"]:
                (self._clip_dir / row["clip_path"]).unlink(missing_ok=True)
            self._db.execute("DELETE FROM detections WHERE id = ?", (row["id"],))
            removed += 1

        if removed:
            LOGGER.info(
                "pruned %d oldest detection(s) to reclaim disk space", removed
            )
        return removed