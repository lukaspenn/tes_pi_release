"""Emotion detection backend using DeepFace library."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

try:
    from deepface import DeepFace
except ImportError:
    DeepFace = None  # type: ignore


@dataclass
class EmotionPrediction:
    """Container for emotion detection results."""

    label: str
    confidence: float
    all_scores: dict[str, float]
    face_bbox: tuple[int, int, int, int]  # (x, y, w, h)
    timestamp: float


class EmotionDetectorDeepFace:
    """DeepFace-based emotion detection with high accuracy."""

    def __init__(
        self,
        model_name: str = "Emotion",
        detector_backend: str = "opencv",
        enforce_detection: bool = False,
    ) -> None:
        """Initialize DeepFace emotion detector.
        
        Args:
            model_name: Model to use (always "Emotion" for emotion detection)
            detector_backend: Face detection backend ('opencv', 'retinaface', 'mtcnn', 'ssd', 'dlib', 'mediapipe')
                - 'opencv': Fast, decent accuracy (recommended for Raspberry Pi)
                - 'retinaface': Best accuracy but slower
                - 'mtcnn': Good balance of speed/accuracy
            enforce_detection: If True, raises exception when no face detected
        """
        if DeepFace is None:
            raise RuntimeError("DeepFace not installed; run: pip install deepface")
        
        self.model_name = model_name
        self.detector_backend = detector_backend
        self.enforce_detection = enforce_detection
        
        # Warm up the model (first call downloads weights)
        logger.info("Initializing DeepFace with backend=%s...", detector_backend)
        try:
            dummy = np.zeros((224, 224, 3), dtype=np.uint8)
            DeepFace.analyze(
                dummy,
                actions=["emotion"],
                detector_backend=detector_backend,
                enforce_detection=False,
                silent=True,
            )
            logger.info("DeepFace emotion detector initialized successfully")
        except Exception as e:
            logger.warning("DeepFace warmup failed: %s", e)

    def detect(self, image: np.ndarray) -> Optional[EmotionPrediction]:
        """Detect emotion from BGR image.
        
        Args:
            image: BGR image from camera (H, W, 3)
            
        Returns:
            EmotionPrediction or None if no face detected
        """
        start = time.perf_counter()
        
        try:
            # DeepFace.analyze returns a list of results (one per detected face)
            assert DeepFace is not None
            results = DeepFace.analyze(  # type: ignore[union-attr]
                image,
                actions=["emotion"],
                detector_backend=self.detector_backend,
                enforce_detection=self.enforce_detection,
                silent=True,
            )
            
            # Handle both single dict and list of dicts
            if not isinstance(results, list):
                results = [results]
            
            if not results:
                return None
            
            # Use the first (largest) detected face
            result = results[0]
            
            # Extract emotion scores
            emotion_scores = result.get("emotion", {})  # type: ignore[union-attr]
            if not emotion_scores:
                return None
            
            # Find dominant emotion
            label = result.get("dominant_emotion", max(emotion_scores, key=emotion_scores.get))  # type: ignore[union-attr,arg-type]
            confidence = emotion_scores.get(label, 0.0) / 100.0  # Convert percentage to [0-1]
            
            # Normalize all scores to [0-1]
            all_scores = {k: v / 100.0 for k, v in emotion_scores.items()}
            
            # Extract face bounding box
            region = result.get("region", {})  # type: ignore[union-attr]

            x = region.get("x", 0)
            y = region.get("y", 0)
            w = region.get("w", 100)
            h = region.get("h", 100)
            face_bbox = (x, y, w, h)
            
            elapsed = time.perf_counter() - start
            logger.debug(
                "DeepFace emotion=%s confidence=%.3f time=%.0fms",
                label,
                confidence,
                elapsed * 1000,
            )
            
            return EmotionPrediction(
                label=label,
                confidence=confidence,
                all_scores=all_scores,
                face_bbox=face_bbox,
                timestamp=time.time(),
            )
            
        except ValueError as e:
            # No face detected
            logger.debug("No face detected: %s", e)
            return None
        except Exception as e:
            logger.error("DeepFace error: %s", e)
            return None

    def close(self) -> None:
        """Clean up resources."""
        pass
