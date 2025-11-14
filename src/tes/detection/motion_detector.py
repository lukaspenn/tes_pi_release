"""Motion and fall detection adapters."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np

from tes.camera.realsense_stream import FrameBundle
from tes.core.events import DetectionEvent, EventType

logger = logging.getLogger(__name__)


@dataclass
class MotionConfig:
    """Configuration parameters for motion detection."""

    fall_confidence_threshold: float = 0.65
    enable_tflite: bool = True
    model_path: Optional[Path] = None
    use_coral: bool = False


class MotionDetector:
    """High-level motion detector with TFLite backend support."""

    def __init__(self, config: MotionConfig | None = None) -> None:
        self._config = config or MotionConfig()
        self._backend = None

        # Try TFLite backend first
        if self._config.enable_tflite:
            try:
                from tes.detection.backends.pose_tflite import FallDetector, MoveNetTFLite

                model_path = self._config.model_path or self._get_default_model_path()
                if model_path and model_path.exists():
                    self._pose_estimator = MoveNetTFLite(
                        model_path=model_path, use_coral=self._config.use_coral
                    )
                    self._fall_detector = FallDetector()
                    self._backend = "tflite"
                    logger.info("TFLite MoveNet backend initialized for motion detection")
                else:
                    logger.warning(
                        "MoveNet model not found at %s; download from: %s",
                        model_path,
                        "https://tfhub.dev/google/lite-model/movenet/singlepose/lightning/tflite/int8/4",
                    )
                    self._backend = "naive"
            except Exception as e:
                logger.warning("TFLite backend unavailable: %s; using naive fallback", e)
                self._backend = "naive"
        else:
            self._backend = "naive"
            logger.info("Using naive motion detector (TFLite disabled)")

    def _get_default_model_path(self) -> Path:
        """Return default model path."""
        # Go up from detection/ -> tes/ -> src/ -> project root/ -> models/
        return Path(__file__).parents[3] / "models" / "movenet_lightning_int8.tflite"

    def analyze(self, frame: FrameBundle) -> Optional[DetectionEvent]:
        """Analyze a frame and return a detection event when confident."""
        timestamp = datetime.utcnow()

        if self._backend == "tflite":
            return self._analyze_tflite(frame, timestamp)
        else:
            return self._analyze_naive(frame, timestamp)

    def _analyze_tflite(self, frame: FrameBundle, timestamp: datetime) -> Optional[DetectionEvent]:
        """Analyze using TFLite MoveNet backend."""
        pose = self._pose_estimator.detect(frame.color)
        if not pose:
            return None

        is_fall, confidence, metadata = self._fall_detector.analyze(pose)
        logger.debug(
            "TFLite fall detection: is_fall=%s confidence=%.2f metadata=%s",
            is_fall,
            confidence,
            metadata,
        )

        if is_fall and confidence >= self._config.fall_confidence_threshold:
            return DetectionEvent(
                event_type=EventType.MOTION,
                label="fall",
                confidence=confidence,
                timestamp=timestamp,
                raw=metadata,
            )
        return None

    def _analyze_naive(self, frame: FrameBundle, timestamp: datetime) -> Optional[DetectionEvent]:
        """Naive fallback: compute depth variance."""
        if frame.depth is None:
            return None
        depth = frame.depth.astype(np.float32)
        variance = float(np.var(depth))
        confidence = float(min(1.0, 1.0 / (1.0 + variance / 5_000_000.0)))
        logger.debug("Naive fall variance=%s confidence=%s", variance, confidence)

        if confidence >= self._config.fall_confidence_threshold:
            return DetectionEvent(
                event_type=EventType.MOTION,
                label="fall",
                confidence=confidence,
                timestamp=timestamp,
                raw={"backend": "naive", "variance": variance},
            )
        return None

    def close(self) -> None:
        if self._backend == "tflite" and hasattr(self, "_pose_estimator"):
            self._pose_estimator.close()
