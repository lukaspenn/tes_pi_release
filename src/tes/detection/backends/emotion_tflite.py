"""Emotion detection backend using lightweight CNN models."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

try:
    import tensorflow as tf
except ImportError:
    tf = None  # type: ignore


# FER2013 emotion labels
EMOTION_LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]


@dataclass
class EmotionPrediction:
    """Container for emotion detection results."""

    label: str
    confidence: float
    all_scores: dict[str, float]
    face_bbox: tuple[int, int, int, int]  # (x, y, w, h)
    timestamp: float


class HaarCascadeFaceDetector:
    """Lightweight face detector using OpenCV Haar Cascade."""

    def __init__(self) -> None:
        try:
            import cv2

            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"  # type: ignore[attr-defined]
            self.detector = cv2.CascadeClassifier(cascade_path)
            if self.detector.empty():
                raise RuntimeError("Failed to load Haar Cascade")
            logger.info("Haar Cascade face detector initialized")
        except ImportError:
            raise RuntimeError("OpenCV not installed; run: pip install opencv-python-headless")

    def detect_faces(self, image: np.ndarray, min_size: tuple[int, int] = (48, 48)) -> list[tuple[int, int, int, int]]:
        """Detect faces in BGR image.

        Args:
            image: BGR image (H, W, 3)
            min_size: Minimum face size (width, height)

        Returns:
            List of face bounding boxes [(x, y, w, h), ...]
        """
        try:
            import cv2

            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        except Exception:
            # Fallback: approximate grayscale
            gray = np.mean(image, axis=2).astype(np.uint8)

        # Improve contrast with CLAHE for low-light robustness
        try:
            import cv2  # local import for optional availability
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            gray = clahe.apply(gray)
        except Exception:
            pass

        param_sets = [
            # scaleFactor, minNeighbors, minSize
            (1.1, 5, min_size),          # original
            (1.05, 4, (40, 40)),         # slightly more aggressive
            (1.03, 3, (32, 32)),         # very aggressive for small faces
        ]

        faces: list[tuple[int, int, int, int]] = []
        for sf, mn, ms in param_sets:
            detected = self.detector.detectMultiScale(gray, scaleFactor=sf, minNeighbors=mn, minSize=ms)
            if len(detected) > 0:
                faces = [tuple(face) for face in detected]  # type: ignore
                break  # use first successful set

        # Optional: fallback to MediaPipe face detection if available and Haar found nothing
        if not faces:
            try:
                import cv2  # noqa: F401
                import mediapipe as mp  # type: ignore[import-not-found]
                mp_face_detection = mp.solutions.face_detection
                with mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.4) as fd:
                    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    result = fd.process(rgb)
                    if result.detections:
                        h, w = image.shape[:2]
                        for det in result.detections:
                            bbox = det.location_data.relative_bounding_box
                            x = int(bbox.xmin * w)
                            y = int(bbox.ymin * h)
                            bw = int(bbox.width * w)
                            bh = int(bbox.height * h)
                            # Clamp values and ensure minimum size
                            x = max(0, x)
                            y = max(0, y)
                            bw = max(min_size[0], min(w - x, bw))
                            bh = max(min_size[1], min(h - y, bh))
                            if bw > 0 and bh > 0:
                                faces.append((x, y, bw, bh))
            except Exception:
                pass

        return faces


class EmotionTFLite:
    """TFLite-based emotion classifier."""

    def __init__(
        self,
        model_path: Path,
        input_size: int = 48,
        use_coral: bool = False,
    ) -> None:
        if tf is None:
            raise RuntimeError("TensorFlow not installed")

        self.model_path = model_path
        self.input_size = input_size
        self.use_coral = use_coral
        self._interpreter: Optional[object] = None
        self._input_details = None
        self._output_details = None
        self._load_model()

    def _load_model(self) -> None:
        """Load TFLite emotion model."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Emotion model not found at {self.model_path}")

        if self.use_coral:
            try:
                from pycoral.utils.edgetpu import make_interpreter  # type: ignore[import-not-found]

                self._interpreter = make_interpreter(str(self.model_path))
                logger.info("Loaded emotion model with Coral TPU delegate")
            except ImportError:
                logger.warning("pycoral not available; using CPU")
                self._interpreter = tf.lite.Interpreter(model_path=str(self.model_path))  # type: ignore[attr-defined]
        else:
            self._interpreter = tf.lite.Interpreter(model_path=str(self.model_path))  # type: ignore[attr-defined]

        self._interpreter.allocate_tensors()  # type: ignore[union-attr]
        self._input_details = self._interpreter.get_input_details()  # type: ignore[union-attr]
        self._output_details = self._interpreter.get_output_details()  # type: ignore[union-attr]
        
        # Detect input type (UINT8 for quantized, FLOAT32 for non-quantized)
        self._input_dtype = self._input_details[0]["dtype"]  # type: ignore[index]
        self._output_dtype = self._output_details[0]["dtype"]  # type: ignore[index]

        
        logger.info(
            "Emotion model loaded: input=%s (dtype=%s) output=%s (dtype=%s)",
            self._input_details[0]["shape"],
            self._input_dtype,
            self._output_details[0]["shape"],
            self._output_dtype,
        )

        # Warm-up with correct dtype
        if self._input_dtype == np.uint8:
            dummy = np.zeros((1, self.input_size, self.input_size, 1), dtype=np.uint8)
        else:
            dummy = np.zeros((1, self.input_size, self.input_size, 1), dtype=np.float32)
        self._run_inference(dummy)
        logger.info("Emotion model warm-up complete")

    def _run_inference(self, image: np.ndarray) -> np.ndarray:
        """Run inference on preprocessed face image."""
        assert self._interpreter is not None
        assert self._input_details is not None
        assert self._output_details is not None
        self._interpreter.set_tensor(self._input_details[0]["index"], image)  # type: ignore[union-attr]
        self._interpreter.invoke()  # type: ignore[union-attr]
        output = self._interpreter.get_tensor(self._output_details[0]["index"])  # type: ignore[union-attr]
        
        # Dequantize output if needed (UINT8 -> FLOAT32)
        if self._output_dtype == np.uint8:
            scale, zero_point = self._output_details[0]["quantization"]  # type: ignore[index]
            if scale > 0:
                output = (output.astype(np.float32) - zero_point) * scale
        
        return output  # type: ignore[return-value]


    def predict(self, face_image: np.ndarray) -> dict[str, float]:
        """Predict emotion from cropped face image (BGR).

        Args:
            face_image: Cropped BGR face image

        Returns:
            Dictionary mapping emotion labels to confidence scores
        """
        try:
            import cv2

            gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
        except Exception:
            gray = np.mean(face_image, axis=2).astype(np.uint8)

        # Resize to model input size
        try:
            import cv2

            resized = cv2.resize(gray, (self.input_size, self.input_size))
        except Exception:
            from PIL import Image

            pil_img = Image.fromarray(gray)
            pil_img = pil_img.resize((self.input_size, self.input_size))
            resized = np.array(pil_img)

        # Normalize and prepare input
        if self._input_dtype == np.uint8:
            # Quantized model expects uint8 [0-255]
            normalized = resized.astype(np.uint8)
        else:
            # Float model expects float32 [0.0-1.0]
            normalized = resized.astype(np.float32) / 255.0
        
        input_tensor = normalized.reshape(1, self.input_size, self.input_size, 1)

        # Run inference
        start = time.perf_counter()
        output = self._run_inference(input_tensor)
        elapsed = time.perf_counter() - start
        logger.debug("Emotion inference took %.3f ms", elapsed * 1000)

        # Convert model outputs to probabilities (apply softmax for stability)
        logits = output[0].astype(np.float32)
        # Guard against extreme values
        max_logit = np.max(logits)
        exp_shifted = np.exp(logits - max_logit)
        sum_exp = np.sum(exp_shifted)
        probabilities = exp_shifted / sum_exp if sum_exp > 0 else np.zeros_like(exp_shifted)
        if len(probabilities) != len(EMOTION_LABELS):
            logger.warning(
                "Model output size mismatch: expected %d, got %d",
                len(EMOTION_LABELS),
                len(probabilities),
            )

        return {label: float(prob) for label, prob in zip(EMOTION_LABELS, probabilities)}

    def close(self) -> None:
        """Clean up resources."""
        self._interpreter = None


class EmotionDetectorBackend:
    """Complete emotion detection pipeline: face detection + emotion classification."""

    def __init__(
        self,
        emotion_model_path: Optional[Path] = None,
        use_coral: bool = False,
        distress_labels: tuple[str, ...] = ("sad", "fear", "angry"),
    ) -> None:
        self.face_detector = HaarCascadeFaceDetector()
        self.distress_labels = set(distress_labels)

        if emotion_model_path and emotion_model_path.exists():
            self.emotion_classifier = EmotionTFLite(
                model_path=emotion_model_path, use_coral=use_coral
            )
            logger.info("Emotion detection backend initialized with TFLite model")
        else:
            self.emotion_classifier = None
            logger.warning(
                "Emotion model not found at %s; falling back to heuristic",
                emotion_model_path,
            )

    def detect(self, image: np.ndarray) -> Optional[EmotionPrediction]:
        """Detect emotion from BGR image.

        Args:
            image: BGR image from camera

        Returns:
            EmotionPrediction or None if no face detected
        """
        # Detect faces
        faces = self.face_detector.detect_faces(image)
        if not faces:
            return None

        # Use largest face
        largest_face = max(faces, key=lambda f: f[2] * f[3])
        x, y, w, h = largest_face

        # Extract face region
        face_roi = image[y : y + h, x : x + w]

        # Predict emotion
        if self.emotion_classifier:
            emotion_scores = self.emotion_classifier.predict(face_roi)
            label = max(emotion_scores, key=emotion_scores.get)  # type: ignore
            confidence = emotion_scores[label]
        else:
            # Heuristic fallback
            label, confidence, emotion_scores = self._heuristic_emotion(face_roi)

        return EmotionPrediction(
            label=label,
            confidence=confidence,
            all_scores=emotion_scores,
            face_bbox=largest_face,
            timestamp=time.time(),
        )

    def _heuristic_emotion(self, face_image: np.ndarray) -> tuple[str, float, dict[str, float]]:
        """Simple brightness-based heuristic for emotion."""
        mean_brightness = float(np.mean(face_image))
        if mean_brightness < 100:
            label = "sad"
            confidence = 0.6
        elif mean_brightness > 150:
            label = "happy"
            confidence = 0.6
        else:
            label = "neutral"
            confidence = 0.5

        scores = {lbl: 0.1 for lbl in EMOTION_LABELS}
        scores[label] = confidence
        return label, confidence, scores

    def is_distress(self, prediction: EmotionPrediction) -> bool:
        """Check if prediction indicates emotional distress."""
        return prediction.label in self.distress_labels

    def close(self) -> None:
        """Clean up resources."""
        if self.emotion_classifier:
            self.emotion_classifier.close()
