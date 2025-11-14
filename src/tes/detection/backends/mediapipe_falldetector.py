"""
MediaPipe Pose-based Fall Detector with Enhanced Reliability
============================================================

Uses MediaPipe Pose for robust skeleton tracking with temporal smoothing
and multi-criteria fall detection to reduce false positives.
"""
import logging
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional, Tuple, Dict
import numpy as np

logger = logging.getLogger(__name__)

try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False
    logger.warning("MediaPipe not available")


@dataclass
class PoseState:
    """Snapshot of pose state for temporal analysis."""
    hip_height: float
    torso_angle: float
    body_velocity: float
    timestamp: float
    confidence: float


class MediaPipeFallDetector:
    """
    Enhanced fall detector using MediaPipe Pose with:
    - Temporal smoothing (multi-frame analysis)
    - Velocity-based fall detection
    - Confidence voting to reduce flickering
    - Multiple fall indicators (angle, height, velocity)
    """
    
    def __init__(
        self,
        model_complexity: int = 1,  # 0=lite, 1=full, 2=heavy
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        temporal_window: int = 15,  # frames for smoothing
        fall_angle_threshold: float = 50.0,  # degrees from vertical
        fall_height_threshold: float = 0.55,  # normalized hip height
        fall_velocity_threshold: float = 0.3,  # normalized units/frame
        confidence_vote_threshold: float = 0.6  # 60% of frames must agree
    ):
        """Initialize MediaPipe fall detector with configurable thresholds."""
        if not MEDIAPIPE_AVAILABLE:
            raise RuntimeError("MediaPipe not installed: pip install mediapipe")
        
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=model_complexity,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        
        # Thresholds
        self.fall_angle_threshold = fall_angle_threshold
        self.fall_height_threshold = fall_height_threshold
        self.fall_velocity_threshold = fall_velocity_threshold
        self.confidence_vote_threshold = confidence_vote_threshold
        
        # Temporal buffers
        self.pose_history = deque(maxlen=temporal_window)
        self.action_history = deque(maxlen=temporal_window)
        
        # State tracking
        self.prev_hip_height = None
        self.prev_timestamp = None
        
        logger.info(f"✓ MediaPipe FallDetector initialized (complexity={model_complexity}, window={temporal_window})")
    
    def process_frame(self, frame_rgb: np.ndarray) -> Tuple[Optional[str], bool, float, Dict]:
        """
        Process frame and detect action.
        
        Args:
            frame_rgb: RGB image (H, W, 3)
        
        Returns:
            (action_name, is_emergency, confidence, metadata)
        """
        try:
            results = self.pose.process(frame_rgb)
            
            if not results.pose_landmarks:
                return "no_person_detected", False, 0.0, {}
            
            # Extract keypoints
            landmarks = results.pose_landmarks.landmark
            current_time = time.time()
            
            # Calculate pose metrics
            pose_state = self._calculate_pose_state(landmarks, current_time)
            if pose_state is None:
                return "low_confidence", False, 0.0, {}
            
            self.pose_history.append(pose_state)
            
            # Multi-criteria fall detection
            action_name, is_emergency, confidence, metadata = self._detect_action(pose_state)
            self.action_history.append((action_name, is_emergency, confidence))
            
            # Temporal voting (reduce flickering)
            if len(self.action_history) >= 5:
                voted_action, voted_emergency, voted_conf = self._vote_on_action()
                metadata['voted'] = True
                return voted_action, voted_emergency, voted_conf, metadata
            
            return action_name, is_emergency, confidence, metadata
            
        except Exception as e:
            logger.debug(f"MediaPipe processing error: {e}")
            return "error", False, 0.0, {"error": str(e)}
    
    def _calculate_pose_state(self, landmarks, current_time: float) -> Optional[PoseState]:
        """Calculate pose metrics from MediaPipe landmarks."""
        # Key landmarks (MediaPipe indices)
        LEFT_SHOULDER = 11
        RIGHT_SHOULDER = 12
        LEFT_HIP = 23
        RIGHT_HIP = 24
        NOSE = 0
        
        # Check visibility
        if (landmarks[LEFT_HIP].visibility < 0.5 or 
            landmarks[RIGHT_HIP].visibility < 0.5 or
            landmarks[LEFT_SHOULDER].visibility < 0.5 or
            landmarks[RIGHT_SHOULDER].visibility < 0.5):
            return None
        
        # Hip center (normalized 0-1)
        hip_y = (landmarks[LEFT_HIP].y + landmarks[RIGHT_HIP].y) / 2
        hip_x = (landmarks[LEFT_HIP].x + landmarks[RIGHT_HIP].x) / 2
        
        # Shoulder center
        shoulder_y = (landmarks[LEFT_SHOULDER].y + landmarks[RIGHT_SHOULDER].y) / 2
        shoulder_x = (landmarks[LEFT_SHOULDER].x + landmarks[RIGHT_SHOULDER].x) / 2
        
        # Torso angle from vertical (0° = upright, 90° = horizontal)
        delta_y = shoulder_y - hip_y
        delta_x = shoulder_x - hip_x
        torso_angle = float(np.degrees(np.arctan2(abs(delta_x), abs(delta_y))))
        
        # Body velocity (if we have previous frame)
        body_velocity = 0.0
        if self.prev_hip_height is not None and self.prev_timestamp is not None:
            dt = current_time - self.prev_timestamp
            if dt > 0:
                body_velocity = abs(hip_y - self.prev_hip_height) / dt
        
        self.prev_hip_height = hip_y
        self.prev_timestamp = current_time
        
        # Average confidence (visibility)
        avg_confidence = float(np.mean([
            landmarks[LEFT_HIP].visibility,
            landmarks[RIGHT_HIP].visibility,
            landmarks[LEFT_SHOULDER].visibility,
            landmarks[RIGHT_SHOULDER].visibility
        ]))
        
        return PoseState(
            hip_height=hip_y,
            torso_angle=torso_angle,
            body_velocity=body_velocity,
            timestamp=current_time,
            confidence=avg_confidence
        )
    
    def _detect_action(self, pose_state: PoseState) -> Tuple[str, bool, float, Dict]:
        """Detect action from pose state using multiple criteria."""
        metadata = {
            'hip_height': pose_state.hip_height,
            'torso_angle': pose_state.torso_angle,
            'body_velocity': pose_state.body_velocity,
            'confidence': pose_state.confidence
        }
        
        # Fall detection: multiple indicators
        is_horizontal = pose_state.torso_angle > self.fall_angle_threshold
        is_low = pose_state.hip_height > self.fall_height_threshold
        is_rapid_descent = pose_state.body_velocity > self.fall_velocity_threshold
        
        fall_score = 0.0
        if is_horizontal:
            fall_score += 0.4
        if is_low:
            fall_score += 0.4
        if is_rapid_descent:
            fall_score += 0.2
        
        metadata['fall_score'] = fall_score
        metadata['is_horizontal'] = is_horizontal
        metadata['is_low'] = is_low
        metadata['is_rapid_descent'] = is_rapid_descent
        
        # Classification
        if fall_score >= 0.7:
            return "fall_emergency", True, min(1.0, fall_score + 0.1), metadata
        elif fall_score >= 0.5:
            return "lying_down_emergency", True, fall_score, metadata
        elif fall_score >= 0.3:
            return "crouching_possibly_distress", False, fall_score, metadata
        else:
            return "normal_activity", False, pose_state.confidence, metadata
    
    def _vote_on_action(self) -> Tuple[str, bool, float]:
        """Temporal voting to smooth action classification."""
        if len(self.action_history) == 0:
            return "normal_activity", False, 0.0
        
        # Count votes for each action
        action_votes = {}
        emergency_votes = 0
        total_conf = 0.0
        
        for action, is_emerg, conf in self.action_history:
            action_votes[action] = action_votes.get(action, 0) + 1
            if is_emerg:
                emergency_votes += 1
            total_conf += conf
        
        # Majority vote for action
        voted_action = max(action_votes, key=action_votes.get)
        voted_emergency = (emergency_votes / len(self.action_history)) >= self.confidence_vote_threshold
        voted_conf = total_conf / len(self.action_history)
        
        return voted_action, voted_emergency, voted_conf
    
    def reset(self):
        """Clear temporal buffers."""
        self.pose_history.clear()
        self.action_history.clear()
        self.prev_hip_height = None
        self.prev_timestamp = None
    
    def close(self):
        """Release MediaPipe resources."""
        self.pose.close()
        logger.info("MediaPipe FallDetector closed")


def test_mediapipe_falldetector():
    """Test MediaPipe fall detector."""
    import cv2
    
    print("\n" + "="*70)
    print("Testing MediaPipe Fall Detector")
    print("="*70 + "\n")
    
    detector = MediaPipeFallDetector(
        model_complexity=1,
        temporal_window=10
    )
    
    # Dummy test with webcam frame
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open webcam for testing")
        return
    
    print("Processing 30 frames...")
    for i in range(30):
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        action, is_emerg, conf, meta = detector.process_frame(frame_rgb)
        
        if i % 10 == 0:
            print(f"Frame {i}: {action} | Emergency: {is_emerg} | Conf: {conf:.2f}")
            if 'fall_score' in meta:
                print(f"  Fall score: {meta['fall_score']:.2f} | Angle: {meta['torso_angle']:.1f}° | Height: {meta['hip_height']:.2f}")
    
    cap.release()
    detector.close()
    
    print("\n" + "="*70)
    print("Test Complete")
    print("="*70 + "\n")


if __name__ == "__main__":
    test_mediapipe_falldetector()
