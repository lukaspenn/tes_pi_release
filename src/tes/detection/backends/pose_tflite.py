"""TensorFlow Lite pose estimation backend using MoveNet."""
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


@dataclass
class PoseKeypoints:
    """Container for detected pose keypoints."""

    keypoints: np.ndarray  # shape: (17, 3) - [y, x, confidence]
    timestamp: float

    # MoveNet keypoint indices
    NOSE = 0
    LEFT_EYE = 1
    RIGHT_EYE = 2
    LEFT_EAR = 3
    RIGHT_EAR = 4
    LEFT_SHOULDER = 5
    RIGHT_SHOULDER = 6
    LEFT_ELBOW = 7
    RIGHT_ELBOW = 8
    LEFT_WRIST = 9
    RIGHT_WRIST = 10
    LEFT_HIP = 11
    RIGHT_HIP = 12
    LEFT_KNEE = 13
    RIGHT_KNEE = 14
    LEFT_ANKLE = 15
    RIGHT_ANKLE = 16

    @property
    def left_hip(self) -> tuple[float, float, float]:
        """Return (y, x, confidence) for left hip."""
        return tuple(self.keypoints[self.LEFT_HIP])  # type: ignore

    @property
    def right_hip(self) -> tuple[float, float, float]:
        """Return (y, x, confidence) for right hip."""
        return tuple(self.keypoints[self.RIGHT_HIP])  # type: ignore

    @property
    def left_shoulder(self) -> tuple[float, float, float]:
        """Return (y, x, confidence) for left shoulder."""
        return tuple(self.keypoints[self.LEFT_SHOULDER])  # type: ignore

    @property
    def right_shoulder(self) -> tuple[float, float, float]:
        """Return (y, x, confidence) for right shoulder."""
        return tuple(self.keypoints[self.RIGHT_SHOULDER])  # type: ignore

    @property
    def hip_center(self) -> tuple[float, float]:
        """Calculate center point between hips."""
        ly, lx, lc = self.left_hip
        ry, rx, rc = self.right_hip
        if lc < 0.3 or rc < 0.3:  # Low confidence
            return (0.0, 0.0)
        return ((ly + ry) / 2, (lx + rx) / 2)

    @property
    def shoulder_center(self) -> tuple[float, float]:
        """Calculate center point between shoulders."""
        ly, lx, lc = self.left_shoulder
        ry, rx, rc = self.right_shoulder
        if lc < 0.3 or rc < 0.3:
            return (0.0, 0.0)
        return ((ly + ry) / 2, (lx + rx) / 2)
    
    @property
    def scores(self) -> np.ndarray:
        """Return confidence scores for all keypoints."""
        return self.keypoints[:, 2]

    def torso_angle(self) -> float:
        """Calculate torso angle from vertical (degrees). 0° = upright, 90° = horizontal."""
        hip_y, hip_x = self.hip_center
        shoulder_y, shoulder_x = self.shoulder_center
        if hip_y == 0.0 or shoulder_y == 0.0:
            return 0.0
        delta_y = shoulder_y - hip_y
        delta_x = shoulder_x - hip_x
        angle_rad = np.arctan2(abs(delta_x), abs(delta_y))
        return float(np.degrees(angle_rad))


class MoveNetTFLite:
    """TFLite-based pose estimator using MoveNet Lightning."""

    MODEL_URL = "https://tfhub.dev/google/lite-model/movenet/singlepose/lightning/tflite/int8/4?lite-format=tflite"
    MODEL_INPUT_SIZE = 192

    def __init__(self, model_path: Optional[Path] = None, use_coral: bool = False) -> None:
        if tf is None:
            raise RuntimeError("TensorFlow not installed; run: pip install tensorflow")

        self.model_path = model_path or self._default_model_path()
        self.use_coral = use_coral
        self._interpreter: Optional[tf.lite.Interpreter] = None  # type: ignore[name-defined]
        self._input_details = None
        self._output_details = None
        self._load_model()

    def _default_model_path(self) -> Path:
        """Return default model path in the models directory."""
        return Path(__file__).parents[3] / "models" / "movenet_lightning_int8.tflite"

    def _load_model(self) -> None:
        """Load TFLite model and allocate tensors."""
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"MoveNet model not found at {self.model_path}. "
                f"Download from: {self.MODEL_URL}"
            )

        delegates = []
        if self.use_coral:
            try:
                from pycoral.utils.edgetpu import make_interpreter  # type: ignore[import-not-found]

                self._interpreter = make_interpreter(str(self.model_path))
                logger.info("Loaded MoveNet with Coral TPU delegate")
            except ImportError:
                logger.warning("pycoral not available; falling back to CPU")
                self._interpreter = tf.lite.Interpreter(model_path=str(self.model_path))  # type: ignore[attr-defined]
        else:
            self._interpreter = tf.lite.Interpreter(model_path=str(self.model_path))  # type: ignore[attr-defined]

        self._interpreter.allocate_tensors()  # type: ignore[union-attr]
        self._input_details = self._interpreter.get_input_details()  # type: ignore[union-attr]
        self._output_details = self._interpreter.get_output_details()  # type: ignore[union-attr]

        logger.info(
            "MoveNet loaded: input_shape=%s output_shape=%s",
            self._input_details[0]["shape"],
            self._output_details[0]["shape"],
        )

        # Warm-up inference
        dummy_input = np.zeros(
            (1, self.MODEL_INPUT_SIZE, self.MODEL_INPUT_SIZE, 3), dtype=np.uint8
        )
        self._run_inference(dummy_input)
        logger.info("MoveNet warm-up complete")

    def _run_inference(self, image: np.ndarray) -> np.ndarray:
        """Run inference on preprocessed image."""
        assert self._interpreter is not None
        assert self._input_details is not None
        assert self._output_details is not None
        self._interpreter.set_tensor(self._input_details[0]["index"], image)  # type: ignore[union-attr]
        self._interpreter.invoke()  # type: ignore[union-attr]
        keypoints = self._interpreter.get_tensor(self._output_details[0]["index"])  # type: ignore[union-attr]
        return keypoints  # type: ignore[return-value]


    def detect(self, image: np.ndarray) -> Optional[PoseKeypoints]:
        """Detect pose keypoints from BGR image.

        Args:
            image: BGR image from camera (H, W, 3)

        Returns:
            PoseKeypoints object or None if detection fails
        """
        start = time.perf_counter()

        # Preprocess: resize to 192x192, convert BGR->RGB
        from PIL import Image

        pil_image = Image.fromarray(image[:, :, ::-1])  # BGR -> RGB
        pil_image = pil_image.resize((self.MODEL_INPUT_SIZE, self.MODEL_INPUT_SIZE))
        input_tensor = np.expand_dims(np.array(pil_image, dtype=np.uint8), axis=0)

        # Run inference
        keypoints = self._run_inference(input_tensor)

        # Output shape: (1, 1, 17, 3) -> (17, 3)
        keypoints = keypoints[0, 0, :, :]

        elapsed = time.perf_counter() - start
        logger.debug("MoveNet inference took %.3f ms", elapsed * 1000)

        return PoseKeypoints(keypoints=keypoints, timestamp=time.time())

    def close(self) -> None:
        """Clean up resources."""
        self._interpreter = None


class FallDetector:
    """Analyzes pose keypoints to detect falls."""

    def __init__(
        self,
        angle_threshold: float = 60.0,
        hip_height_threshold: float = 0.6,
        confidence_threshold: float = 0.3,
    ) -> None:
        self.angle_threshold = angle_threshold
        self.hip_height_threshold = hip_height_threshold
        self.confidence_threshold = confidence_threshold
        self._prev_hip_height: Optional[float] = None
        self._prev_timestamp: Optional[float] = None

    def analyze(self, pose: PoseKeypoints) -> tuple[bool, float, dict]:
        """Analyze pose for fall indicators.

        Returns:
            (is_fall, confidence, metadata)
        """
        metadata = {}

        # Check torso angle
        torso_angle = pose.torso_angle()
        metadata["torso_angle"] = torso_angle

        # Check hip height (normalized to frame height)
        hip_y, hip_x = pose.hip_center
        metadata["hip_height"] = hip_y

        # Check keypoint confidence
        avg_confidence = float(np.mean(pose.keypoints[:, 2]))
        metadata["avg_keypoint_confidence"] = avg_confidence

        if avg_confidence < self.confidence_threshold:
            return False, 0.0, metadata

        # Fall indicators:
        # 1. Torso angle > threshold (person is horizontal)
        # 2. Hip height > threshold (person is low in frame)
        is_horizontal = torso_angle > self.angle_threshold
        is_low = hip_y > self.hip_height_threshold

        # Calculate velocity if we have previous frame
        if self._prev_hip_height is not None and self._prev_timestamp is not None:
            dt = pose.timestamp - self._prev_timestamp
            if dt > 0:
                velocity = (hip_y - self._prev_hip_height) / dt
                metadata["fall_velocity"] = velocity
                is_falling_fast = velocity > 0.5  # Rapid downward movement
            else:
                is_falling_fast = False
        else:
            is_falling_fast = False

        self._prev_hip_height = hip_y
        self._prev_timestamp = pose.timestamp

        # Combine indicators
        fall_score = 0.0
        if is_horizontal:
            fall_score += 0.5
        if is_low:
            fall_score += 0.3
        if is_falling_fast:
            fall_score += 0.2

        is_fall = fall_score >= 0.6
        confidence = min(1.0, fall_score)

        metadata["fall_score"] = fall_score
        metadata["is_horizontal"] = is_horizontal
        metadata["is_low"] = is_low

        return is_fall, confidence, metadata
