"""Facial emotion detection adapters."""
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
class EmotionConfig:
    """Configuration for emotion detection."""

    distress_labels: tuple[str, ...] = ("sad", "fear", "angry")
    confidence_threshold: float = 0.6
    enable_tflite: bool = True
    model_path: Optional[Path] = None
    use_coral: bool = False


class EmotionDetector:
    """High-level emotion detector with TFLite backend support."""

    def __init__(self, config: EmotionConfig | None = None) -> None:
        self._config = config or EmotionConfig()
        self._backend = None

        # Try DeepFace first (best accuracy, no training needed)
        if self._config.enable_tflite:
            try:
                from tes.detection.backends.emotion_deepface import EmotionDetectorDeepFace

                self._detector = EmotionDetectorDeepFace(
                    detector_backend="opencv",  # Fast, suitable for Raspberry Pi
                    enforce_detection=False,
                )
                self._backend = "deepface"
                logger.info("DeepFace emotion backend initialized (no training needed!)")
            except Exception as e:
                logger.warning("DeepFace backend unavailable: %s; trying TFLite fallback", e)
                self._backend = self._try_tflite_backend()
        else:
            self._backend = "heuristic"
            logger.info("Using heuristic emotion detector (DeepFace disabled)")

    def _try_tflite_backend(self) -> str:
        """Try to initialize TFLite backend as fallback."""
        try:
            from tes.detection.backends.emotion_tflite import EmotionDetectorBackend

            model_path = self._config.model_path or self._get_default_model_path()
            self._detector = EmotionDetectorBackend(
                emotion_model_path=model_path if model_path and model_path.exists() else None,
                use_coral=self._config.use_coral,
                distress_labels=self._config.distress_labels,
            )
            return "tflite"
        except Exception as e:
            logger.warning("TFLite backend unavailable: %s; using heuristic", e)
            return "heuristic"

    def _get_default_model_path(self) -> Path:
        """Return default model path."""
        # Go up from detection/ -> tes/ -> src/ -> project root/ -> models/
        return Path(__file__).parents[3] / "models" / "emotion_classifier_int8.tflite"

    def analyze(self, frame: FrameBundle) -> Optional[DetectionEvent]:
        timestamp = datetime.utcnow()

        if self._backend in ("deepface", "tflite"):
            prediction = self._detector.detect(frame.color)
            if not prediction:
                logger.info("%s: No face detected", self._backend)
                return None

            label = prediction.label
            confidence = prediction.confidence
            face_bbox = prediction.face_bbox
            all_scores = getattr(prediction, "all_scores", None)
            logger.info("%s emotion=%s confidence=%.3f bbox=%s", self._backend, label, confidence, face_bbox)
        else:
            label, confidence, raw_details = self._heuristic(frame.color)
            face_bbox = None
            all_scores = None
            logger.info("Heuristic emotion=%s confidence=%.3f", label, confidence)

        # Return event if confidence threshold is met (regardless of label)
        if confidence >= self._config.confidence_threshold:
            raw_data = {
                "backend": self._backend,
                "is_distress": label in self._config.distress_labels
            }
            if face_bbox is not None:
                raw_data["face_bbox"] = face_bbox
            if all_scores is not None:
                raw_data["scores"] = all_scores
            
            return DetectionEvent(
                event_type=EventType.EMOTION,
                label=label,
                confidence=confidence,
                timestamp=timestamp,
                raw=raw_data,
            )
        return None

    @staticmethod
    def _heuristic(image: np.ndarray) -> tuple[str, float, dict[str, float | str]]:
        """Simple heuristic: low brightness implies sadness/distress."""
        mean_brightness = float(np.mean(image))
        confidence = max(0.0, min(1.0, (128.0 - mean_brightness) / 128.0))
        label = "sad" if confidence > 0.5 else "neutral"
        logger.debug("Heuristic brightness=%s label=%s confidence=%s", mean_brightness, label, confidence)
        return label, confidence, {"backend": "heuristic", "mean_brightness": mean_brightness}
