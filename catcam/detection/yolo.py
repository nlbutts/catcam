"""In-process YOLO cat detector built on ultralytics (YOLO26)."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

from ..config import PROJECT_ROOT, YoloSettings

LOGGER = logging.getLogger(__name__)

# Bright green boxes so cats pop against most rooms.
_BOX_COLOR = (80, 220, 100)
_LABEL_COLOR = (0, 0, 0)


@dataclass(slots=True)
class Detection:
    label: str
    confidence: float
    bbox_xyxy: Sequence[float]


@dataclass(slots=True)
class DetectionResult:
    detections: list[Detection]
    annotated_frame: np.ndarray
    inference_time_ms: float
    target_present: bool
    labels: list[str]


class YoloDetector:
    """Runs YOLO26 inference on frames and annotates target animals (cats)."""

    def __init__(self, cfg: YoloSettings) -> None:
        self._cfg = cfg
        self._targets = set(cfg.target_labels) or {"cat"}
        self._model = None
        self._load_lock = threading.Lock()

    @property
    def model_loaded(self) -> bool:
        return self._model is not None

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        with self._load_lock:
            if self._model is None:
                from ultralytics import YOLO  # heavy import, deferred on purpose

                model_path = Path(self._cfg.model_path)
                if not model_path.is_absolute():
                    model_path = PROJECT_ROOT / model_path
                if not model_path.exists() and model_path.suffix == ".engine":
                    # Engine not exported on this machine — use the .pt weights.
                    pt_path = model_path.with_suffix(".pt")
                    if pt_path.exists():
                        LOGGER.warning(
                            "engine %s missing; falling back to %s",
                            model_path.name, pt_path.name,
                        )
                        model_path = pt_path
                if not model_path.exists():
                    # Fall back to the bare name so ultralytics auto-downloads it.
                    LOGGER.warning(
                        "model file %s missing; letting ultralytics fetch it", model_path
                    )
                    model_path = Path(model_path.name)
                LOGGER.info("loading YOLO model %s", model_path)
                start = time.perf_counter()
                self._model = YOLO(str(model_path))
                LOGGER.info("YOLO model ready in %.1fs", time.perf_counter() - start)
        return self._model

    def detect(
        self, frame_bgr: np.ndarray, confidence: Optional[float] = None
    ) -> DetectionResult:
        threshold = (
            float(confidence) if confidence is not None else self._cfg.confidence_threshold
        )
        start = time.perf_counter()
        model = self._ensure_model()
        results = model.predict(
            frame_bgr,
            imgsz=self._cfg.image_size,
            device=self._cfg.device,
            conf=threshold,
            verbose=False,
        )
        inference_ms = (time.perf_counter() - start) * 1000.0

        detections: list[Detection] = []
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None or len(boxes) == 0:
                continue
            names = result.names
            for xyxy, conf, cls in zip(
                boxes.xyxy.cpu().numpy(),
                boxes.conf.cpu().numpy(),
                boxes.cls.cpu().numpy(),
            ):
                label = str(names[int(cls)])
                if label not in self._targets:
                    continue
                detections.append(
                    Detection(
                        label=label,
                        confidence=float(conf),
                        bbox_xyxy=[float(v) for v in xyxy],
                    )
                )

        detections.sort(key=lambda d: d.confidence, reverse=True)
        annotated = self._draw(frame_bgr.copy(), detections)
        return DetectionResult(
            detections=detections,
            annotated_frame=annotated,
            inference_time_ms=round(inference_ms, 1),
            target_present=bool(detections),
            labels=[d.label for d in detections],
        )

    @staticmethod
    def _draw(frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
        for det in detections:
            x1, y1, x2, y2 = (int(v) for v in det.bbox_xyxy)
            cv2.rectangle(frame, (x1, y1), (x2, y2), _BOX_COLOR, 2)
            text = f"{det.label} {det.confidence:.2f}"
            (tw, th), baseline = cv2.getTextSize(
                text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            top = max(y1 - th - baseline - 6, 0)
            cv2.rectangle(
                frame, (x1, top), (x1 + tw + 6, top + th + baseline + 4), _BOX_COLOR, -1
            )
            cv2.putText(
                frame,
                text,
                (x1 + 3, top + th + 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                _LABEL_COLOR,
                2,
            )
        return frame