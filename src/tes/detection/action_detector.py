"""
Action Detection Module
=======================

High-level wrapper combining:
1. Pose estimation (MoveNet for keypoints)
2. Action classification (EfficientGCN for temporal modeling)
3. Fall detection (heuristic-based on pose keypoints)
4. Threat assessment (NTU action → threat level mapping)

Integrates with TES pipeline for elderly monitoring.
"""

import numpy as np
from typing import Optional, Dict, Tuple
from pathlib import Path
from datetime import datetime

# TES core imports (use canonical definitions)
from ..core.events import DetectionEvent, EventType

# Backend imports
from .backends.pose_tflite import MoveNetTFLite
from .backends.action_gcn import ActionGCNBackend


class ActionDetector:
    """
    High-level action detection combining pose + action classification.
    
    Pipeline:
    1. Extract skeleton keypoints from frame (MoveNet)
    2. Buffer skeleton sequence
    3. Classify action (EfficientGCN + threat mapping)
    4. Check fall heuristics (backup detection)
    5. Generate detection event
    """
    
    def __init__(
        self,
        pose_model_path: str = "models/movenet_lightning_int8.tflite",
        action_model_path: str = "models/2005_EfficientGCN-B2_ntu-xsub.pth.tar",
        sequence_length: int = 64,
        fall_detection_enabled: bool = True,
        confidence_threshold: float = 0.65
    ):
        """
        Initialize action detector.
        
        Args:
            pose_model_path: Path to MoveNet TFLite model
            action_model_path: Path to EfficientGCN checkpoint
            sequence_length: Number of frames to buffer for action classification
            fall_detection_enabled: Enable heuristic fall detection
            confidence_threshold: Minimum confidence for action detection
        """
        self.sequence_length = sequence_length
        self.fall_detection_enabled = fall_detection_enabled
        self.confidence_threshold = confidence_threshold
        
        # Initialize pose estimation backend
        print("[ActionDetector] Initializing pose estimation...")
        self.pose_backend = MoveNetTFLite(model_path=Path(pose_model_path))
        
        # Initialize action classification backend
        print("[ActionDetector] Initializing action classification...")
        self.action_backend = ActionGCNBackend(
            model_path=action_model_path,
            sequence_length=sequence_length,
            num_classes=60,  # NTU RGB+D 60
            confidence_threshold=confidence_threshold
        )
        
        # Fall detection state
        self.last_fall_time = None
        self.fall_cooldown = 5.0  # seconds
        
        # Joint mapping: MoveNet (17 joints) → NTU (25 joints)
        self._init_joint_mapping()
        
        print("[ActionDetector] Ready")
    
    def _init_joint_mapping(self):
        """
        Initialize joint mapping from MoveNet (17 joints) to NTU (25 joints).
        
        MoveNet joints (COCO format):
        0=nose, 1=left_eye, 2=right_eye, 3=left_ear, 4=right_ear,
        5=left_shoulder, 6=right_shoulder, 7=left_elbow, 8=right_elbow,
        9=left_wrist, 10=right_wrist, 11=left_hip, 12=right_hip,
        13=left_knee, 14=right_knee, 15=left_ankle, 16=right_ankle
        
        NTU joints:
        0=spine_base, 1=spine_mid, 2=neck, 3=head, 4=left_shoulder,
        5=left_elbow, 6=left_wrist, 7=left_hand, 8=right_shoulder,
        9=right_elbow, 10=right_wrist, 11=right_hand, 12=left_hip,
        13=left_knee, 14=left_ankle, 15=left_foot, 16=right_hip,
        17=right_knee, 18=right_ankle, 19=right_foot, 20=spine_shoulder,
        21-24=hand tips/thumbs
        """
        self.joint_mapping = {
            0: 3,   # nose → head
            5: 4,   # left_shoulder → left_shoulder
            6: 8,   # right_shoulder → right_shoulder
            7: 5,   # left_elbow → left_elbow
            8: 9,   # right_elbow → right_elbow
            9: 6,   # left_wrist → left_wrist
            10: 10, # right_wrist → right_wrist
            11: 12, # left_hip → left_hip
            12: 16, # right_hip → right_hip
            13: 13, # left_knee → left_knee
            14: 17, # right_knee → right_knee
            15: 14, # left_ankle → left_ankle
            16: 18, # right_ankle → right_ankle
        }
        
        # Interpolate missing joints
        self.interpolated_joints = {
            0: [11, 12],  # spine_base = avg(left_hip, right_hip)
            1: [11, 12, 5, 6],  # spine_mid = avg(hips, shoulders)
            2: [5, 6],  # neck = avg(shoulders)
            20: [5, 6],  # spine_shoulder = avg(shoulders)
        }
    
    def _map_movenet_to_ntu(self, movenet_keypoints: np.ndarray) -> np.ndarray:
        """
        Map MoveNet 17-joint skeleton to NTU 25-joint skeleton.
        
        Args:
            movenet_keypoints: (17, 3) array [y, x, confidence]
        
        Returns:
            ntu_skeleton: (3, 25) array [x, y, visibility]
        """
        ntu_skeleton = np.zeros((3, 25), dtype=np.float32)
        
        # Direct mapping
        for movenet_idx, ntu_idx in self.joint_mapping.items():
            if movenet_idx < len(movenet_keypoints):
                y, x, conf = movenet_keypoints[movenet_idx]
                ntu_skeleton[0, ntu_idx] = x  # X coordinate
                ntu_skeleton[1, ntu_idx] = y  # Y coordinate
                ntu_skeleton[2, ntu_idx] = conf  # Visibility/confidence
        
        # Interpolate missing joints
        for ntu_idx, source_indices in self.interpolated_joints.items():
            valid_sources = []
            for src_idx in source_indices:
                if ntu_skeleton[2, src_idx] > 0.3:  # Confidence threshold
                    valid_sources.append(src_idx)
            
            if valid_sources:
                # Average position of valid source joints
                ntu_skeleton[0, ntu_idx] = np.mean([ntu_skeleton[0, i] for i in valid_sources])
                ntu_skeleton[1, ntu_idx] = np.mean([ntu_skeleton[1, i] for i in valid_sources])
                ntu_skeleton[2, ntu_idx] = np.mean([ntu_skeleton[2, i] for i in valid_sources])
        
        return ntu_skeleton
    
    def _check_fall_heuristics(self, ntu_skeleton: np.ndarray) -> Tuple[bool, float]:
        """
        Heuristic-based fall detection using skeleton keypoints.
        
        Criteria:
        1. Hip height below threshold (person on ground)
        2. Torso nearly horizontal (head-hip angle < 30°)
        3. Low overall confidence (motion blur during fall)
        
        Args:
            ntu_skeleton: (3, 25) NTU skeleton
        
        Returns:
            (is_fall, confidence)
        """
        # Extract key joints
        head = ntu_skeleton[:2, 3]  # X, Y
        left_hip = ntu_skeleton[:2, 12]
        right_hip = ntu_skeleton[:2, 16]
        
        # Check if joints are valid (confidence > 0)
        if ntu_skeleton[2, 3] < 0.3 or ntu_skeleton[2, 12] < 0.3:
            return False, 0.0
        
        # Compute hip center
        hip_center = (left_hip + right_hip) / 2.0
        
        # Criterion 1: Hip height (normalized, 0=bottom, 1=top of frame)
        hip_height = hip_center[1]
        low_hip = hip_height > 0.7  # Lower in image = higher Y value
        
        # Criterion 2: Torso angle
        torso_vec = head - hip_center
        torso_angle = np.abs(np.arctan2(torso_vec[1], torso_vec[0])) * 180 / np.pi
        horizontal_torso = torso_angle > 60  # Nearly horizontal (> 60° from vertical)
        
        # Criterion 3: Rapid vertical displacement (needs temporal data)
        # This would be computed from skeleton buffer in action backend
        
        # Combine criteria
        if low_hip and horizontal_torso:
            confidence = 0.75  # High confidence fall
            return True, confidence
        elif low_hip or horizontal_torso:
            confidence = 0.50  # Possible fall
            return True, confidence
        else:
            return False, 0.0
    
    def analyze(self, frame: np.ndarray) -> Optional[DetectionEvent]:
        """
        Analyze frame for action and fall detection.
        
        Args:
            frame: RGB image (H, W, 3)
        
        Returns:
            DetectionEvent with action classification and threat assessment,
            or None if no significant action detected
        """
        # Extract pose keypoints
        pose_result = self.pose_backend.detect(frame)
        
        if not pose_result or len(pose_result.keypoints) == 0:
            return None
        
        # Map to NTU skeleton format
        ntu_skeleton = self._map_movenet_to_ntu(pose_result.keypoints)
        
        # Add to action classification buffer
        self.action_backend.add_skeleton(ntu_skeleton)
        
        # Check if ready for action classification
        if not self.action_backend.is_ready():
            return None
        
        # Classify action
        action_result = self.action_backend.predict()
        
        if not action_result or action_result['confidence'] < self.confidence_threshold:
            return None
        
        # Check fall heuristics (backup detection)
        fall_detected = False
        fall_confidence = 0.0
        
        if self.fall_detection_enabled:
            fall_detected, fall_confidence = self._check_fall_heuristics(ntu_skeleton)
            
            # Cooldown check (avoid repeated fall alerts)
            if fall_detected and self.last_fall_time:
                elapsed = (datetime.now() - self.last_fall_time).total_seconds()
                if elapsed < self.fall_cooldown:
                    fall_detected = False
        
        # Override action result if fall detected with high confidence
        if fall_detected and fall_confidence > 0.7:
            action_result['action_id'] = 42  # NTU action 42 = falling
            action_result['action_name'] = 'falling'
            action_result['confidence'] = fall_confidence
            action_result['threat_level'] = 4  # Critical
            action_result['threat_name'] = 'Critical-Emergency'
            action_result['trigger_rgb'] = True
            action_result['priority'] = 'CRITICAL'
            self.last_fall_time = datetime.now()
        
        # Create detection event
        event = DetectionEvent(
            event_type=EventType.ACTION,
            label=action_result['action_name'],
            confidence=action_result['confidence'],
            timestamp=datetime.now(),
            raw={
                'action_id': action_result['action_id'],
                'threat_level': action_result['threat_level'],
                'threat_name': action_result['threat_name'],
                'trigger_rgb': action_result['trigger_rgb'],
                'priority': action_result['priority'],
                'fall_detected': fall_detected,
                'fall_confidence': fall_confidence,
                'skeleton': ntu_skeleton.tolist(),
                'keypoints': pose_result.keypoints.tolist()  # Store MoveNet keypoints for visualization
            }
        )
        
        return event
    
    def reset(self):
        """Reset skeleton buffer and state."""
        self.action_backend.reset()
        self.last_fall_time = None
    
    def get_buffer_status(self) -> Dict:
        """Get current buffer status."""
        return {
            'buffer_size': len(self.action_backend.skeleton_buffer),
            'sequence_length': self.sequence_length,
            'ready': self.action_backend.is_ready(),
            'frame_count': self.action_backend.frame_count
        }


# Testing function
def test_action_detector():
    """Test ActionDetector with dummy video frames."""
    import cv2
    
    print("\n" + "="*70)
    print("Testing ActionDetector")
    print("="*70 + "\n")
    
    # Initialize detector
    detector = ActionDetector(
        sequence_length=32,  # Shorter for testing
        fall_detection_enabled=True
    )
    
    print("\n[Test] Processing dummy frames...")
    
    # Simulate video frames
    for frame_idx in range(40):
        # Create dummy frame (480x640 RGB)
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        # Analyze frame
        event = detector.analyze(frame)
        
        if event:
            print(f"\n[Frame {frame_idx}] Action detected!")
            print(f"  Action: {event.label}")
            print(f"  Confidence: {event.confidence*100:.1f}%")
            print(f"  Threat Level: {event.raw['threat_level']} ({event.raw['threat_name']})")
            
            if event.raw['fall_detected']:
                print(f"  🚨 FALL DETECTED (confidence: {event.raw['fall_confidence']*100:.1f}%)")
            
            if event.raw['trigger_rgb']:
                print(f"  📹 RGB Trigger: {event.raw['priority']} priority")
        
        # Show buffer status every 10 frames
        if frame_idx % 10 == 0:
            status = detector.get_buffer_status()
            print(f"\n[Buffer] {status['buffer_size']}/{status['sequence_length']} frames")
    
    print("\n" + "="*70)
    print("Test Complete")
    print("="*70 + "\n")


if __name__ == "__main__":
    test_action_detector()
