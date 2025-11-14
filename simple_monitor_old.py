#!/usr/bin/env python3
"""
SIMPLE TES MONITOR - exactly what you asked for:
- 3 emotions: happy, distress, neutral
- Detect falls + emergencies
- Call API when emergency happens
"""
import os
import sys
import time
import logging
import cv2
import numpy as np
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Import DeepFace for emotion detection
try:
    from deepface import DeepFace
    DEEPFACE_AVAILABLE = True
except ImportError:
    DEEPFACE_AVAILABLE = False
    logger.error("DeepFace not installed! Install with: pip install deepface")


class SimpleEmotionDetector:
    """Detect 3 emotions: happy, distress, neutral using DeepFace."""
    
    def __init__(self):
        if not DEEPFACE_AVAILABLE:
            raise RuntimeError("DeepFace required for emotion detection")
        
        logger.info("Initializing DeepFace emotion detector...")
        # Warmup
        dummy = np.zeros((224, 224, 3), dtype=np.uint8)
        try:
            DeepFace.analyze(dummy, actions=["emotion"], detector_backend="opencv", 
                           enforce_detection=False, silent=True)
            logger.info("✓ DeepFace ready")
        except Exception as e:
            logger.warning(f"Warmup warning: {e}")
    
    def detect(self, frame):
        """
        Detect emotion from frame.
        Returns: (emotion, confidence) where emotion is 'happy', 'distress', or 'neutral'
        """
        try:
            # Ensure frame is valid BGR format
            if len(frame.shape) != 3 or frame.shape[2] != 3:
                logger.warning(f"Invalid frame shape: {frame.shape}")
                return None, 0.0
            
            results = DeepFace.analyze(
                frame,
                actions=["emotion"],
                detector_backend="opencv",
                enforce_detection=False,
                silent=True
            )
            if not isinstance(results, list):
                results = [results]
            if not results:
                return None, 0.0
            result = results[0]
            emotion_scores = result.get("emotion", {})
            if not emotion_scores:
                return None, 0.0
            
            # Get raw scores (0-100)
            happy_score = emotion_scores.get("happy", 0.0) / 100.0
            distress_emotions = ["sad", "angry", "fear", "disgust"]
            distress_score = sum(emotion_scores.get(e, 0.0) for e in distress_emotions) / 400.0
            neutral_score = emotion_scores.get("neutral", 0.0) / 100.0
            
            # Require minimum confidence threshold to classify as emotion
            MIN_CONFIDENCE = 0.35  # 35% minimum for reliability
            
            # Return dominant emotion with threshold
            if happy_score > max(distress_score, neutral_score) and happy_score > MIN_CONFIDENCE:
                return "happy", happy_score
            elif distress_score > neutral_score and distress_score > MIN_CONFIDENCE:
                return "distress", distress_score
            elif neutral_score > MIN_CONFIDENCE:
                return "neutral", neutral_score
            else:
                # All scores too low, return None
                return None, 0.0
        except Exception as e:
            logger.debug(f"Detection error: {e}")
            return None, 0.0


class MLActionDetector:
    """ML-based action detection using MoveNet pose estimation."""
    
    def __init__(self, use_coral=False):
        # Import detection backends
        sys.path.insert(0, str(Path(__file__).parent / "src"))
        from tes.detection.backends.pose_tflite import MoveNetTFLite, FallDetector
        from tes.detection.backends.binary_action_classifier import BinaryActionClassifier
        
        # Check for Coral TPU availability
        coral_available = False
        if use_coral:
            try:
                import pycoral
                coral_available = True
                logger.info("🚀 Coral TPU detected - enabling hardware acceleration")
            except ImportError:
                logger.info("Coral TPU not available, using CPU")
        
        # Load MoveNet model
        model_path = Path(__file__).parent / "models" / "movenet_lightning_int8.tflite"
        self.pose_estimator = MoveNetTFLite(model_path=model_path, use_coral=coral_available)
        self.fall_detector = FallDetector(
            angle_threshold=60.0,
            hip_height_threshold=0.6,
            confidence_threshold=0.4  # Increased from 0.3 for reliability
        )
        self.action_classifier = BinaryActionClassifier()
        
        # Action history for smoothing
        self.action_history = []
        self.pose_history = []
        
        backend = "Coral TPU" if coral_available else "CPU"
        logger.info(f"✓ ML Action detector ready (MoveNet + Binary Classifier on {backend})")
    
    def detect_action(self, frame):
        """
        Detect action from frame using MoveNet pose estimation.
        Returns: (action_name, is_dangerous, confidence)
        """
        try:
            # Get pose keypoints
            pose = self.pose_estimator.detect(frame)
            if pose is None or len(pose.keypoints) == 0:
                return None, False, 0.0
        except Exception as e:
            logger.warning(f"Pose detection failed: {e}")
            return None, False, 0.0
        
        # Store pose history
        self.pose_history.append(pose)
        if len(self.pose_history) > 10:
            self.pose_history.pop(0)
        
        # Detect fall using pose-based analysis
        is_fall, fall_conf, metadata = self.fall_detector.analyze(pose)
        
        if is_fall:
            # Classify as dangerous fall
            return "falling", True, fall_conf
        
        # Analyze pose for other actions
        action_name, is_dangerous, confidence = self._classify_pose(pose)
        
        return action_name, is_dangerous, confidence
    
    def _classify_pose(self, pose):
        """
        Classify pose into actions.
        Returns: (action_name, is_dangerous, confidence)
        """
        keypoints = pose.keypoints
        scores = pose.scores
        
        # Average confidence
        avg_conf = float(np.mean(scores))
        
        if avg_conf < 0.3:
            return "unknown", False, avg_conf
        
        # Get key body points
        nose = keypoints[0]
        left_shoulder = keypoints[5]
        right_shoulder = keypoints[6]
        left_hip = keypoints[11]
        right_hip = keypoints[12]
        
        # Calculate body orientation
        shoulder_center_y = (left_shoulder[1] + right_shoulder[1]) / 2
        hip_center_y = (left_hip[1] + right_hip[1]) / 2
        
        # Detect lying down (dangerous if unconscious)
        if abs(shoulder_center_y - hip_center_y) < 0.1 and avg_conf > 0.5:
            return "lying_down", True, avg_conf
        
        # Detect crouching/sitting (could be distress)
        if nose[1] > hip_center_y and avg_conf > 0.5:
            return "crouching", True, 0.6
        
        # Default: standing/normal
        return "standing", False, avg_conf


def call_emergency_api(emotion, action, confidence):
    """Call your API when emergency is detected."""
    logger.warning(f"🚨 EMERGENCY DETECTED: emotion={emotion}, action={action}, confidence={confidence:.2f}")
    
    # TODO: Replace with your actual API call
    # Example:
    # import requests
    # response = requests.post(
    #     "https://your-api.com/emergency",
    #     json={
    #         "emotion": emotion,
    #         "action": action,
    #         "confidence": confidence,
    #         "timestamp": time.time()
    #     }
    # )
    
    logger.info("→ API call would happen here (not implemented yet)")


def main():
    """Main monitoring loop."""
    logger.info("=" * 60)
    logger.info("SIMPLE TES MONITOR")
    logger.info("- Emotions: happy, distress, neutral")
    logger.info("- Actions: fall detection + emergencies")
    logger.info("- API call on emergency")
    logger.info("=" * 60)
    
    # Initialize detectors
    emotion_detector = SimpleEmotionDetector()
    
    # Check for Coral TPU
    use_coral = os.getenv("TES_USE_CORAL", "0") == "1"
    action_detector = MLActionDetector(use_coral=use_coral)
    
    # Open camera (RealSense RGB is /dev/video4)
    camera_id = int(os.getenv("TES_CAMERA_ID", "4"))
    
    # Try multiple backends in order of preference
    backends = [
        (cv2.CAP_V4L2, "V4L2"),
        (cv2.CAP_ANY, "Auto")
    ]
    
    cap = None
    for backend, name in backends:
        cap = cv2.VideoCapture(camera_id, backend)
        if cap.isOpened():
            logger.info(f"Camera opened with {name} backend")
            break
    
    if not cap or not cap.isOpened():
        logger.error(f"Cannot open camera {camera_id}")
        return 1
    
    # Set camera properties BEFORE first read
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    # Force BGR format (most reliable)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc('M','J','P','G'))
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimize latency
    
    # Enable auto-exposure and auto-white-balance for better image quality
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3)  # Auto mode
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
    
    # Flush first few frames (often corrupted)
    for _ in range(5):
        cap.read()
    
    # Read a test frame to verify format
    ret_test, frame_test = cap.read()
    if ret_test:
        mean_val = frame_test.mean()
        mean_bgr = frame_test.mean(axis=(0,1))
        logger.info(f"Test frame: shape={frame_test.shape}, mean={mean_val:.1f}, BGR=({mean_bgr[0]:.1f},{mean_bgr[1]:.1f},{mean_bgr[2]:.1f})")
        
        # Warn if frame looks corrupted
        if mean_val < 10 or mean_val > 245:
            logger.warning(f"Test frame looks corrupted! Mean={mean_val:.1f}")
    else:
        logger.error("Failed to read test frame")
        return 1
    
    logger.info(f"✓ Camera {camera_id} opened: 640x480@30fps")
    
    # Setup display
    display = os.getenv("DISPLAY", ":0")
    os.environ["DISPLAY"] = display
    
    cv2.namedWindow("TES Monitor", cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty("TES Monitor", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    
    logger.info("✓ Display ready on %s", display)
    logger.info("Press 'q' to quit")
    logger.info("")
    
    frame_count = 0
    fps_start = time.time()
    fps = 0
    last_emergency_time = 0
    emergency_cooldown = 10
    emotion = None
    emotion_conf = 0.0
    is_fall = False
    fall_conf = 0.0
    action_name = None
    is_dangerous = False
    action_conf = 0.0
    # Smoothing: keep last 10 emotions, detect every 5 frames (not 10)
    emotion_history = []
    SMOOTH_FRAMES = 10
    DETECT_INTERVAL = 5  # Detect every 5 frames for better responsiveness
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                logger.error("Failed to read frame")
                break
            
            # Validate frame (detect corruption)
            frame_mean = frame.mean()
            if frame_mean < 5 or frame_mean > 250:
                logger.warning(f"Corrupted frame detected (mean={frame_mean:.1f}), skipping")
                continue
            
            frame_count += 1
            
            # Detect every 5 frames for emotion (balance between speed and accuracy)
            if frame_count % DETECT_INTERVAL == 0:
                detected_emotion, detected_conf = emotion_detector.detect(frame)
                if detected_emotion:
                    emotion_history.append((detected_emotion, detected_conf))
                    if len(emotion_history) > SMOOTH_FRAMES:
                        emotion_history.pop(0)
                # Smoothing: majority vote
                if emotion_history:
                    votes = {}
                    for e, c in emotion_history:
                        votes[e] = votes.get(e, 0) + 1
                    # Find emotion with highest vote count
                    emotion = max(votes, key=lambda k: votes[k])
                    # Average confidence for majority emotion
                    confs = [c for e, c in emotion_history if e == emotion]
                    emotion_conf = np.mean(confs) if confs else 0.0
                else:
                    emotion = None
                    emotion_conf = 0.0
            
            # ML Action detection (every frame for safety)
            action_name, is_dangerous, action_conf = action_detector.detect_action(frame)
            is_fall = (action_name == "falling" and is_dangerous)
            fall_conf = action_conf if is_fall else 0.0
            
            # Emergency logic (ML-based with improved thresholds)
            current_time = time.time()
            if current_time - last_emergency_time > emergency_cooldown:
                # Emergency if distress (>60%) OR dangerous action (>70%)
                if emotion == "distress" and emotion_conf > 0.6:
                    logger.info(f"🚨 DISTRESS EMERGENCY: {emotion_conf:.0%} confidence")
                    call_emergency_api(emotion, "distress_detected", emotion_conf)
                    last_emergency_time = current_time
                elif is_dangerous and action_conf > 0.7:
                    logger.info(f"🚨 ACTION EMERGENCY: {action_name} at {action_conf:.0%} confidence")
                    call_emergency_api(emotion or "neutral", f"dangerous_action_{action_name}", action_conf)
                    last_emergency_time = current_time
            
            # Calculate FPS
            if frame_count % 30 == 0:
                fps = 30 / (time.time() - fps_start)
                fps_start = time.time()
            
            # Draw overlay
            h, w = frame.shape[:2]
            
            # Title at top
            cv2.putText(frame, "Third Eye Shield", (20, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
            
            # Emotion display
            if emotion:
                if emotion == "happy":
                    color = (0, 255, 0)  # Green
                elif emotion == "distress":
                    color = (0, 0, 255)  # Red
                else:
                    color = (255, 255, 255)  # White
                
                text = f"Emotion: {emotion.upper()} ({emotion_conf:.0%})"
            else:
                color = (128, 128, 128)  # Gray
                text = "Emotion: Detecting..."
            
            cv2.putText(frame, text, (20, 100),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            
            # Action display (ML-based)
            if action_name:
                if is_dangerous:
                    action_color = (0, 0, 255)  # Red - Dangerous
                    threat_label = "Threat"
                else:
                    action_color = (0, 255, 0)  # Green - Normal
                    threat_label = "Normal"
                
                action_text = f"Action: {action_name.replace('_', ' ').title()} ({threat_label})"
            else:
                action_color = (128, 128, 128)  # Gray
                action_text = "Action: Detecting..."
            
            cv2.putText(frame, action_text, (20, 150),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, action_color, 2)

            # Show frame
            cv2.imshow("TES Monitor", frame)
            
            # Check for quit
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                logger.info("Quit requested")
                break
    
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        logger.info("Cleanup complete")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
