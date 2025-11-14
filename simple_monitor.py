#!/usr/bin/env python3
"""
OPTIMIZED TES MONITOR - Production-ready version
- ML-based emotion detection (DeepFace)
- ML-based action detection (MoveNet + Binary Classifier)
- Coral TPU support
- Robust camera handling
- Improved reliability and performance
"""
import os
import sys
import time
import logging
import cv2
import numpy as np
from pathlib import Path
from collections import deque

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Import DeepFace
try:
    from deepface import DeepFace
    DEEPFACE_AVAILABLE = True
except ImportError:
    DEEPFACE_AVAILABLE = False
    logger.error("DeepFace not installed!")

# Import requests for API
try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False
    logger.warning("requests not available for API calls")

# Import MediaPipe fall detector
try:
    from tes.detection.backends.mediapipe_falldetector import MediaPipeFallDetector
    MEDIAPIPE_AVAILABLE = True
except Exception as e:
    MEDIAPIPE_AVAILABLE = False
    logger.warning(f"MediaPipe fall detector unavailable: {e}")


class PersonalizedEmotionDetector:
    """Personalized emotion detector with optional user calibration.
    
    Supports two modes:
    1. Standard: Uses fixed thresholds (default)
    2. Calibrated: User provides baseline emotion samples; detector adjusts to their facial structure
    """

    def __init__(self, use_calibration: bool = False):
        if not DEEPFACE_AVAILABLE:
            raise RuntimeError("DeepFace required")

        self.use_calibration = use_calibration
        self.calibration_data = {}  # {emotion: [score_samples]}
        self.calibrated_thresholds = {}
        
        logger.info("Initializing DeepFace (personalized emotion backend)...")
        dummy = np.zeros((128, 128, 3), dtype=np.uint8)
        try:
            DeepFace.analyze(dummy, actions=["emotion"], detector_backend="opencv",
                             enforce_detection=False, silent=True)
            logger.info("✓ DeepFace ready (warm-up complete)")
        except Exception as e:
            logger.warning(f"Warmup warning: {e}")
    
    def calibrate_emotion(self, frame, target_emotion: str) -> bool:
        """Collect calibration sample for specific emotion."""
        try:
            results = DeepFace.analyze(frame, actions=["emotion"], 
                                     detector_backend="opencv",
                                     enforce_detection=False, silent=True)
            if not isinstance(results, list):
                results = [results]
            if not results:
                return False
            
            emotion_scores = results[0].get("emotion", {})
            if not emotion_scores:
                return False
            
            if target_emotion not in self.calibration_data:
                self.calibration_data[target_emotion] = []
            self.calibration_data[target_emotion].append(emotion_scores)
            return True
        except Exception as e:
            logger.debug(f"Calibration error: {e}")
            return False
    
    def finalize_calibration(self):
        """Compute personalized thresholds from calibration samples."""
        if not self.calibration_data:
            logger.warning("No calibration data; using default thresholds")
            return
        
        # Calculate average emotion scores for each calibrated emotion
        for emotion, samples in self.calibration_data.items():
            if len(samples) < 3:
                logger.warning(f"Insufficient samples for {emotion} (need >=3, got {len(samples)})")
                continue
            
            # Average across samples
            avg_scores = {}
            for key in samples[0].keys():
                avg_scores[key] = np.mean([s[key] for s in samples])
            
            self.calibrated_thresholds[emotion] = avg_scores
        
        logger.info(f"✓ Calibration complete for {len(self.calibrated_thresholds)} emotions")
        self.use_calibration = True

    def detect(self, frame):
        """Detect emotion with personalized or standard thresholds."""
        try:
            if frame is None or frame.size == 0:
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

            # Standard aggregation
            happy = emotion_scores.get("happy", 0.0)
            neutral = emotion_scores.get("neutral", 0.0)
            sad = emotion_scores.get("sad", 0.0)
            angry = emotion_scores.get("angry", 0.0)
            fear = emotion_scores.get("fear", 0.0)
            disgust = emotion_scores.get("disgust", 0.0)

            distress_raw = (sad * 1.2 + fear * 1.1 + angry * 1.0 + disgust * 0.9)
            distress_pct = min(100.0, distress_raw)

            happy_score = happy / 100.0
            neutral_score = neutral / 100.0
            distress_score = distress_pct / 100.0

            # Apply calibrated or default thresholds
            if self.use_calibration and self.calibrated_thresholds:
                # Compare current scores to calibrated baselines
                # If happy score is close to calibrated happy baseline, boost it
                if "happy" in self.calibrated_thresholds:
                    calib_happy = self.calibrated_thresholds["happy"].get("happy", 50.0) / 100.0
                    if abs(happy_score - calib_happy) < 0.15:  # within 15% of baseline
                        happy_score *= 1.1  # boost confidence
                
                if "distress" in self.calibrated_thresholds:
                    # Check if any distress emotion matches baseline
                    calib_distress_scores = []
                    for emot in ["sad", "angry", "fear"]:
                        if emot in self.calibrated_thresholds.get("distress", {}):
                            calib_distress_scores.append(
                                self.calibrated_thresholds["distress"][emot] / 100.0
                            )
                    if calib_distress_scores:
                        avg_calib_distress = np.mean(calib_distress_scores)
                        if abs(distress_score - avg_calib_distress) < 0.15:
                            distress_score *= 1.1
            
            # Thresholds
            HAPPY_MIN = 0.40
            DISTRESS_MIN = 0.38
            NEUTRAL_MIN = 0.45

            # Priority: distress > happy > neutral
            if distress_score >= DISTRESS_MIN and distress_score >= happy_score * 0.9:
                return "distress", float(distress_score)
            if happy_score >= HAPPY_MIN and happy_score > distress_score:
                return "happy", float(happy_score)
            if neutral_score >= NEUTRAL_MIN and neutral_score > max(distress_score, happy_score):
                return "neutral", float(neutral_score)
            return None, 0.0
        except Exception as e:
            logger.debug(f"Emotion detection error: {e}")
            return None, 0.0


class OptimizedActionDetector:
    """Enhanced heuristic action detector with temporal smoothing.

    Improvements:
    - Temporal voting to reduce classification flickering
    - Multi-frame confidence accumulation
    - Stricter fall detection (multiple criteria)
    """

    def __init__(self, use_coral=False):
        sys.path.insert(0, str(Path(__file__).parent / "src"))
        from tes.detection.backends.pose_tflite import MoveNetTFLite, FallDetector

        # Coral TPU check
        coral_available = False
        if use_coral:
            try:
                import pycoral  # noqa: F401
                coral_available = True
                logger.info("🚀 Coral TPU enabled for pose")
            except ImportError:
                logger.info("Coral TPU not available, using CPU")

        model_path = Path(__file__).parent / "models" / "movenet_lightning_int8.tflite"
        self.pose_estimator = MoveNetTFLite(model_path=model_path, use_coral=coral_available)
        self.fall_detector = FallDetector(
            angle_threshold=50.0,  # stricter
            hip_height_threshold=0.60,
            confidence_threshold=0.50
        )
        self.pose_history = []
        self.action_history = deque(maxlen=10)  # temporal voting
        backend = "Coral TPU" if coral_available else "CPU (XNNPACK)"
        logger.info(f"✓ Enhanced heuristic action detector ready on {backend}")

    def detect_action(self, frame):
        try:
            pose = self.pose_estimator.detect(frame)
            if pose is None or len(pose.keypoints) == 0:
                self.action_history.append(("normal_activity", False, 0.0))
                return self._vote_on_action()
        except Exception as e:
            logger.debug(f"Pose error: {e}")
            return "normal_activity", False, 0.0

        self.pose_history.append(pose)
        if len(self.pose_history) > 10:
            self.pose_history.pop(0)

        is_fall, fall_conf, _ = self.fall_detector.analyze(pose)
        if is_fall and fall_conf > 0.75:  # stricter threshold
            action = ("fall_emergency", True, fall_conf)
        else:
            action_name, is_dangerous, confidence = self._classify_pose(pose)
            action = (action_name, is_dangerous, confidence)
        
        self.action_history.append(action)
        return self._vote_on_action()
    
    def _vote_on_action(self):
        """Temporal majority vote to reduce flickering."""
        if len(self.action_history) < 5:
            # Not enough history; return latest
            if self.action_history:
                return self.action_history[-1]
            return "normal_activity", False, 0.0
        
        # Count votes
        action_votes = {}
        emergency_count = 0
        total_conf = 0.0
        
        for act, is_emerg, conf in self.action_history:
            action_votes[act] = action_votes.get(act, 0) + 1
            if is_emerg:
                emergency_count += 1
            total_conf += conf
        
        # Majority action
        voted_action = max(action_votes, key=action_votes.get)
        voted_emergency = (emergency_count / len(self.action_history)) >= 0.6
        voted_conf = total_conf / len(self.action_history)
        
        return voted_action, voted_emergency, voted_conf

    def _classify_pose(self, pose):
        kp = pose.keypoints
        scores = pose.scores
        avg_conf = float(np.mean(scores))
        if avg_conf < 0.40:  # stricter confidence
            return "normal_activity", False, avg_conf

        nose = kp[0]
        left_shoulder = kp[5]
        right_shoulder = kp[6]
        left_hip = kp[11]
        right_hip = kp[12]
        shoulder_center_y = (left_shoulder[1] + right_shoulder[1]) / 2
        hip_center_y = (left_hip[1] + right_hip[1]) / 2

        # Horizontal alignment (lying down) - more strict
        torso_horizontal = abs(shoulder_center_y - hip_center_y) < 0.10
        if torso_horizontal and avg_conf > 0.60:
            return "lying_down_emergency", True, avg_conf
        
        # Crouching - more conservative
        if nose[1] > hip_center_y + 0.05 and avg_conf > 0.55:
            return "crouching_emergency", True, 0.70
        
        return "normal_activity", False, avg_conf


class MediaPipeActionDetector:
    """MediaPipe-based action detector wrapper with temporal smoothing."""
    
    def __init__(self):
        if not MEDIAPIPE_AVAILABLE:
            raise RuntimeError("MediaPipe fall detector not available")
        
        from tes.detection.backends.mediapipe_falldetector import MediaPipeFallDetector
        self.detector = MediaPipeFallDetector(
            model_complexity=1,
            temporal_window=12,
            fall_angle_threshold=50.0,
            fall_height_threshold=0.55,
            confidence_vote_threshold=0.6
        )
        logger.info("✓ MediaPipe action detector ready (robust fall detection)")
    
    def detect_action(self, frame):
        """Detect action from BGR frame."""
        try:
            import cv2
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            action_name, is_dangerous, confidence, metadata = self.detector.process_frame(frame_rgb)
            return action_name, is_dangerous, confidence
        except Exception as e:
            logger.debug(f"MediaPipe action error: {e}")
            return "normal_activity", False, 0.0
    
    def close(self):
        self.detector.close()


class GCNActionDetector:
    """EfficientGCN-based action detector (emergency focused).

    Integrates MoveNet for skeleton extraction and EfficientGCN backend for temporal
    action analysis. Only returns emergency actions; everything else collapses to 'normal_activity'.
    """

    def __init__(self, use_coral=False):
        from tes.detection.backends.pose_tflite import MoveNetTFLite
        from tes.detection.backends.action_gcn import ActionGCNBackend

        # Coral for pose only (GCN runs on CPU currently)
        coral_available = False
        if use_coral:
            try:
                import pycoral  # noqa: F401
                coral_available = True
                logger.info("🚀 Coral TPU enabled for pose (GCN on CPU)")
            except ImportError:
                logger.info("Coral TPU not available; using CPU for pose + GCN")

        model_path = Path(__file__).parent / "models" / "movenet_lightning_int8.tflite"
        self.pose_estimator = MoveNetTFLite(model_path=model_path, use_coral=coral_available)

        gcn_checkpoint = Path(__file__).parent / "models" / "2005_EfficientGCN-B2_ntu-xsub.pth.tar"
        if not gcn_checkpoint.exists():
            raise FileNotFoundError(f"EfficientGCN checkpoint missing: {gcn_checkpoint}")
        self.gcn = ActionGCNBackend(model_path=str(gcn_checkpoint), sequence_length=32, num_classes=60)
        self.last_prediction = None
        logger.info("✓ GCN action detector ready (sequence_length=32, emergency-focused)")

    def _movenet_to_ntu_skeleton(self, pose) -> np.ndarray:
        """Map MoveNet 17 keypoints to NTU's 25-joint format (approximate).
        Returns skeleton array shape (3,25) with (x,y,z/conf). Missing joints remain zeros.
        """
        kp = pose.keypoints  # (17,3) [y,x,conf]
        skeleton = np.zeros((3,25), dtype=float)
        # Mapping dictionary: MoveNet index -> NTU joint index
        mapping = {
            0: 3,  # nose -> head
            1: 18, # left eye
            2: 19, # right eye
            3: 20, # left ear
            4: 21, # right ear
            5: 4,  # left shoulder
            6: 8,  # right shoulder
            7: 5,  # left elbow
            8: 9,  # right elbow
            9: 6,  # left wrist
            10:10, # right wrist
            11:12, # left hip
            12:15, # right hip
            13:13, # left knee
            14:16, # right knee
            15:14, # left ankle
            16:17  # right ankle
        }
        for mi, ni in mapping.items():
            y, x, c = kp[mi]
            skeleton[0, ni] = x
            skeleton[1, ni] = y
            skeleton[2, ni] = c
        # Derive spine & neck joints
        # Base spine (0) = avg hips, Mid spine (1) = avg of base & shoulders, Neck (2)=avg shoulders
        left_hip_y, left_hip_x, _ = kp[11]
        right_hip_y, right_hip_x, _ = kp[12]
        base_spine_x = (left_hip_x + right_hip_x) / 2
        base_spine_y = (left_hip_y + right_hip_y) / 2
        left_sh_y, left_sh_x, _ = kp[5]
        right_sh_y, right_sh_x, _ = kp[6]
        neck_x = (left_sh_x + right_sh_x) / 2
        neck_y = (left_sh_y + right_sh_y) / 2
        mid_spine_x = (base_spine_x + neck_x) / 2
        mid_spine_y = (base_spine_y + neck_y) / 2
        skeleton[0,0] = base_spine_x; skeleton[1,0] = base_spine_y
        skeleton[0,2] = neck_x; skeleton[1,2] = neck_y
        skeleton[0,1] = mid_spine_x; skeleton[1,1] = mid_spine_y
        return skeleton

    def detect_action(self, frame):
        try:
            pose = self.pose_estimator.detect(frame)
            if pose is None or len(pose.keypoints) == 0:
                return "normal_activity", False, 0.0
        except Exception as e:
            logger.debug(f"Pose error (GCN): {e}")
            return "normal_activity", False, 0.0

        skeleton = self._movenet_to_ntu_skeleton(pose)
        try:
            self.gcn.add_skeleton(skeleton)
        except Exception as e:
            logger.debug(f"Skeleton add error: {e}")
            return "normal_activity", False, 0.0

        prediction = None
        if self.gcn.is_ready():
            prediction = self.gcn.predict()
            self.gcn.reset()  # start new sequence for responsiveness
            self.last_prediction = prediction

        if prediction:
            threat_level = prediction['threat_level']
            confidence = prediction['confidence']
            # Emergency if critical (level 4) or high aggressive (>=3 with confidence >0.7)
            if threat_level >= 4 or (threat_level >= 3 and confidence > 0.70):
                return f"{prediction['threat_name'].lower()}_emergency", True, confidence
            # Suspicious (Level 2) if threat_level == 2
            if threat_level == 2 and confidence > 0.60:
                return "suspicious_activity", False, confidence
            return "normal_activity", False, confidence
        return "normal_activity", False, 0.0


def call_emergency_api(emotion, action, confidence):
    """Emergency API call with DeepSeek integration."""
    logger.warning(f"🚨 EMERGENCY: emotion={emotion}, action={action}, confidence={confidence:.0%}")
    
    if not REQUESTS_AVAILABLE:
        logger.info("→ API call skipped (requests not installed)")
        return
    
    api_key = "sk-d2bffe57bc304842bb55f792e918d097"
    api_url = "https://api.deepseek.com/v1/chat/completions"
    
    # Construct emergency message
    message = f"""EMERGENCY ALERT:
Emotion: {emotion}
Action: {action}
Confidence: {confidence:.0%}
Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}

Please assess this elderly monitoring alert and recommend immediate actions."""
    
    try:
        payload = {
            "model": "deepseek-chat",
            "messages": [
                {"role": "system", "content": "You are an AI assistant for elderly care monitoring. Provide concise emergency response recommendations."},
                {"role": "user", "content": message}
            ],
            "max_tokens": 150,
            "temperature": 0.3
        }
        
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        
        response = requests.post(api_url, json=payload, headers=headers, timeout=10)
        
        if response.status_code == 200:
            result = response.json()
            ai_response = result.get("choices", [{}])[0].get("message", {}).get("content", "No response")
            logger.info(f"✓ API Response: {ai_response[:100]}...")
        else:
            logger.error(f"API error {response.status_code}: {response.text}")
    
    except Exception as e:
        logger.error(f"API call failed: {e}")


def main():
    """Main loop."""
    logger.info("=" * 60)
    logger.info("ENHANCED TES MONITOR (MediaPipe + Personalized Emotion)")
    logger.info("- Camera: RealSense RGB with auto-exposure")
    logger.info("- Emotion: DeepFace with optional personalization (~15Hz)")
    logger.info("- Action: MediaPipe Pose (temporal smoothing) + fallbacks")
    logger.info("- Emergency: Continuous distress (10s) / Medical emergency actions")
    logger.info("- API: DeepSeek emergency alerts enabled")
    logger.info("=" * 60)
    
    # Initialize detectors
    use_calibration = os.getenv("TES_EMOTION_CALIBRATE", "0") == "1"
    emotion_detector = PersonalizedEmotionDetector(use_calibration=use_calibration)
    
    use_coral = os.getenv("TES_USE_CORAL", "0") == "1"
    use_mediapipe = os.getenv("TES_USE_MEDIAPIPE", "1") == "1"
    use_gcn = os.getenv("TES_USE_GCN", "0") == "1"
    
    # Action detector priority: MediaPipe > GCN > Heuristic
    action_detector = None
    if use_mediapipe and MEDIAPIPE_AVAILABLE:
        try:
            action_detector = MediaPipeActionDetector()
        except Exception as e:
            logger.warning(f"MediaPipe unavailable ({e}); trying fallback")
    
    if action_detector is None and use_gcn:
        try:
            action_detector = GCNActionDetector(use_coral=use_coral)
        except Exception as e:
            logger.warning(f"GCN backend unavailable ({e}); using heuristic fallback")
    
    if action_detector is None:
        action_detector = OptimizedActionDetector(use_coral=use_coral)
    
    # Camera setup
    camera_id = int(os.getenv("TES_CAMERA_ID", "4"))
    
    # Try backends
    backends = [(cv2.CAP_V4L2, "V4L2"), (cv2.CAP_ANY, "Auto")]
    cap = None
    for backend, name in backends:
        cap = cv2.VideoCapture(camera_id, backend)
        if cap.isOpened():
            logger.info(f"Camera opened with {name} backend")
            break
    
    if not cap or not cap.isOpened():
        logger.error(f"Cannot open camera {camera_id}")
        return 1
    
    # Configure camera
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc('M','J','P','G'))
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3)
    
    # Flush initial frames
    for _ in range(5):
        cap.read()
    
    # Test frame
    ret_test, frame_test = cap.read()
    if ret_test:
        mean_bgr = frame_test.mean(axis=(0,1))
        logger.info(f"✓ Test frame OK: BGR=({mean_bgr[0]:.1f},{mean_bgr[1]:.1f},{mean_bgr[2]:.1f})")
    else:
        logger.error("Failed to read test frame")
        return 1
    
    logger.info(f"✓ Camera {camera_id} ready: 640x480@30fps")
    
    # Display setup
    display = os.getenv("DISPLAY", ":0")
    os.environ["DISPLAY"] = display
    cv2.namedWindow("TES Monitor", cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty("TES Monitor", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    logger.info(f"✓ Display ready on {display}")
    logger.info("Press 'q' to quit\n")
    
    # Emotion calibration mode
    if use_calibration:
        logger.info("="*60)
        logger.info("EMOTION CALIBRATION MODE")
        logger.info("Please show the following emotions when prompted:")
        logger.info("  1. Neutral (10 samples)")
        logger.info("  2. Happy (10 samples)")
        logger.info("  3. Distress/Sad (10 samples)")
        logger.info("="*60)
        
        calibration_emotions = [
            ("neutral", 10),
            ("happy", 10),
            ("distress", 10)
        ]
        
        for emotion_name, num_samples in calibration_emotions:
            logger.info(f"\nShow '{emotion_name}' emotion...")
            time.sleep(2)  # Give user time to prepare
            
            collected = 0
            while collected < num_samples:
                ret, frame = cap.read()
                if not ret:
                    continue
                
                if emotion_detector.calibrate_emotion(frame, emotion_name):
                    collected += 1
                    logger.info(f"  Collected {collected}/{num_samples} samples for {emotion_name}")
                    time.sleep(0.5)  # Space out samples
            
            logger.info(f"✓ {emotion_name.capitalize()} calibration complete")
        
        emotion_detector.finalize_calibration()
        logger.info("\n✓ Full calibration complete! Starting monitoring...\n")
        time.sleep(2)
    
    # State variables
    frame_count = 0
    fps_start = time.time()
    fps = 0
    last_emergency_time = 0
    emergency_cooldown = 10
    emotion = None
    emotion_conf = 0.0
    action_name = None
    is_dangerous = False
    action_conf = 0.0
    emotion_history = []
    distress_start_time = None  # for continuous distress timing
    distress_emergency_fired = False
    DISTRESS_PERSIST_SECONDS = float(os.getenv("TES_DISTRESS_PERSIST", "10"))  # required continuous seconds
    DETECT_INTERVAL = 2  # faster emotion refresh (~15 FPS at 30 camera FPS)
    SMOOTH_FRAMES = 6    # shorter smoothing window for responsiveness
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                logger.error("Failed to read frame")
                break
            
            # Validate
            frame_mean = frame.mean()
            if frame_mean < 5 or frame_mean > 250:
                logger.warning(f"Corrupted frame (mean={frame_mean:.1f})")
                continue
            
            frame_count += 1
            
            # Emotion detection (higher frequency)
            if frame_count % DETECT_INTERVAL == 0:
                detected_emotion, detected_conf = emotion_detector.detect(frame)
                if detected_emotion:
                    emotion_history.append((detected_emotion, detected_conf))
                    if len(emotion_history) > SMOOTH_FRAMES:
                        emotion_history.pop(0)
                
                # Majority vote
                if emotion_history:
                    votes = {}
                    for e, c in emotion_history:
                        votes[e] = votes.get(e, 0) + 1
                    emotion = max(votes, key=lambda k: votes[k])
                    confs = [c for e, c in emotion_history if e == emotion]
                    emotion_conf = np.mean(confs) if confs else 0.0
                else:
                    emotion = None
                    emotion_conf = 0.0

            # Track continuous distress period
            if emotion == "distress" and emotion_conf >= 0.50:  # emergency threshold unchanged
                if distress_start_time is None:
                    distress_start_time = time.time()
            else:
                # reset when distress ends
                distress_start_time = None
                distress_emergency_fired = False
            
            # Action detection (every frame)
            action_name, is_dangerous, action_conf = action_detector.detect_action(frame)
            is_fall = ("fall" in action_name and is_dangerous)
            
            # Emergency detection (higher thresholds)
            current_time = time.time()
            if current_time - last_emergency_time > emergency_cooldown:
                # Continuous distress requirement (only fire once per continuous episode)
                if distress_start_time and not distress_emergency_fired and (current_time - distress_start_time) >= DISTRESS_PERSIST_SECONDS:
                    logger.info(f"🚨 DISTRESS EMERGENCY (continuous {current_time - distress_start_time:.1f}s): {emotion_conf:.0%}")
                    call_emergency_api("distress", "distress_detected_continuous", emotion_conf)
                    last_emergency_time = current_time
                    distress_emergency_fired = True
                # Action emergency: dangerous action (Level 3)
                elif is_dangerous and action_conf >= 0.70:
                    logger.info(f"🚨 ACTION EMERGENCY: {action_name} ({action_conf:.0%})")
                    call_emergency_api(emotion or "unknown", action_name, action_conf)
                    last_emergency_time = current_time
            
            # Calculate FPS
            if frame_count % 30 == 0:
                fps = 30 / (time.time() - fps_start)
                fps_start = time.time()
            
            # Draw overlay
            h, w = frame.shape[:2]
            
            # Title
            cv2.putText(frame, "Third Eye Shield", (20, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
            
            # Emotion
            if emotion:
                if emotion == "happy":
                    color = (0, 255, 0)
                elif emotion == "distress":
                    color = (0, 0, 255)
                else:
                    color = (255, 255, 255)
                text = f"Emotion: {emotion.upper()} ({emotion_conf:.0%})"
            else:
                color = (128, 128, 128)
                text = "Emotion: Detecting..."
            cv2.putText(frame, text, (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            
            # Action level mapping (3 levels)
            if action_name:
                if is_dangerous:
                    level = 3
                    level_label = "Medical Emergency"
                    action_color = (0, 0, 255)
                elif action_name == "suspicious_activity":
                    level = 2
                    level_label = "Potential Intruder"
                    action_color = (0, 255, 255)
                else:
                    level = 1
                    level_label = "Normal Activity"
                    action_color = (0, 255, 0)
                clean_name = action_name.replace('_', ' ').title()
                action_text = f"Action: {clean_name} [L{level}:{level_label}]"
            else:
                action_color = (128, 128, 128)
                action_text = "Action: Detecting..."
            cv2.putText(frame, action_text, (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, action_color, 2)
            
            # FPS & distress timer overlay
            overlay_text = f"FPS: {fps:.1f}"
            if distress_start_time and not distress_emergency_fired:
                elapsed_distress = time.time() - distress_start_time
                overlay_text += f"  Distress: {elapsed_distress:.1f}s/{DISTRESS_PERSIST_SECONDS:.0f}s"
            cv2.putText(frame, overlay_text, (20, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Show
            cv2.imshow("TES Monitor", frame)
            
            # Check quit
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
