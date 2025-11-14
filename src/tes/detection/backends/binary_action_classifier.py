"""
Binary Action Classifier - Dangerous vs Normal
Simplified for TES prototype demo
"""
import numpy as np
from typing import Optional, Dict
from dataclasses import dataclass


@dataclass
class ActionClassification:
    """Binary action classification result."""
    is_dangerous: bool
    confidence: float
    action_name: str
    description: str


class BinaryActionClassifier:
    """
    Simplified binary classifier for actions:
    - DANGEROUS: Falls, medical emergencies, violent actions
    - NORMAL: Walking, sitting, standing, everyday activities
    """
    
    # NTU-60 action IDs that are dangerous/alarming
    DANGEROUS_ACTIONS = {
        # Falls and medical emergencies
        43: "falling",
        44: "touch head (headache)",
        45: "touch chest (heart pain)",
        46: "touch back (back pain)",
        47: "touch neck (neck pain)",
        
        # Violent actions
        9: "punching/slapping",
        10: "kicking",
        11: "pushing",
        12: "pat on back (could be choking help)",
        
        # High-risk movements
        33: "falling down",
        34: "jump up",
        
        # Medical distress
        39: "sneeze/cough (illness)",
        40: "staggering",
        41: "falling",
        42: "touch head (dizziness)",
    }
    
    # All other actions are considered normal
    NORMAL_ACTIONS = {
        1: "drink water",
        2: "eat meal",
        3: "brushing teeth",
        4: "brushing hair",
        5: "drop",
        6: "pick up",
        7: "throw",
        8: "sitting down",
        13: "wear jacket",
        14: "take off jacket",
        15: "wear shoe",
        16: "take off shoe",
        17: "wear on glasses",
        18: "take off glasses",
        19: "put on hat",
        20: "take off hat",
        21: "cheer up",
        22: "hand waving",
        23: "kicking something",
        24: "reach into pocket",
        25: "hopping",
        26: "jump up",
        27: "phone call",
        28: "playing with phone",
        29: "typing on keyboard",
        30: "pointing",
        31: "taking selfie",
        32: "check time (on watch)",
        35: "clapping",
        36: "reading",
        37: "writing",
        38: "tear up paper",
        48: "walking",
        49: "running",
        50: "jogging",
        51: "walking",
        52: "exercising",
        53: "ball play",
        54: "lay down",
        55: "standing up",
        56: "sitting down",
        57: "standing",
        58: "lying",
        59: "walking",
        60: "sitting",
    }
    
    def __init__(self):
        """Initialize binary classifier."""
        self.total_dangerous = len(self.DANGEROUS_ACTIONS)
        self.total_normal = len(self.NORMAL_ACTIONS)
        print(f"[BinaryActionClassifier] Initialized: {self.total_dangerous} dangerous, {self.total_normal} normal actions")
    
    def classify_action_id(self, action_id: int, confidence: float) -> ActionClassification:
        """
        Classify an NTU-60 action ID as dangerous or normal.
        
        Args:
            action_id: NTU-60 action ID (1-60)
            confidence: Model confidence (0-1)
        
        Returns:
            ActionClassification with binary label
        """
        if action_id in self.DANGEROUS_ACTIONS:
            return ActionClassification(
                is_dangerous=True,
                confidence=confidence,
                action_name=self.DANGEROUS_ACTIONS[action_id],
                description="⚠️ DANGEROUS - Requires immediate attention"
            )
        else:
            action_name = self.NORMAL_ACTIONS.get(action_id, f"action_{action_id}")
            return ActionClassification(
                is_dangerous=False,
                confidence=confidence,
                action_name=action_name,
                description="✓ Normal activity"
            )
    
    def classify_from_raw(self, raw_detection: Dict) -> Optional[ActionClassification]:
        """
        Classify from raw detection dictionary.
        
        Args:
            raw_detection: Dict with 'action_id' and 'confidence'
        
        Returns:
            ActionClassification or None if invalid
        """
        if not raw_detection:
            return None
        
        action_id = raw_detection.get('action_id')
        confidence = raw_detection.get('confidence', 0.0)
        
        if action_id is None:
            return None
        
        return self.classify_action_id(action_id, confidence)


def get_danger_level(is_dangerous: bool, emotion_distress: bool) -> tuple[str, tuple]:
    """
    Get combined danger level from action and emotion.
    
    Args:
        is_dangerous: Action is classified as dangerous
        emotion_distress: Emotion is distress (sad/angry/fear)
    
    Returns:
        (level_name, color_bgr) tuple
    """
    if is_dangerous and emotion_distress:
        return ("CRITICAL", (0, 0, 255))  # Red
    elif is_dangerous:
        return ("HIGH", (0, 100, 255))  # Orange
    elif emotion_distress:
        return ("MEDIUM", (0, 255, 255))  # Yellow
    else:
        return ("LOW", (0, 255, 0))  # Green


# Test the classifier
if __name__ == "__main__":
    classifier = BinaryActionClassifier()
    
    # Test dangerous actions
    print("\n=== Testing Dangerous Actions ===")
    for action_id in [43, 44, 45, 9, 10]:
        result = classifier.classify_action_id(action_id, 0.85)
        print(f"Action {action_id}: {result.action_name}")
        print(f"  Dangerous: {result.is_dangerous}")
        print(f"  {result.description}")
    
    # Test normal actions
    print("\n=== Testing Normal Actions ===")
    for action_id in [1, 8, 22, 48]:
        result = classifier.classify_action_id(action_id, 0.85)
        print(f"Action {action_id}: {result.action_name}")
        print(f"  Dangerous: {result.is_dangerous}")
        print(f"  {result.description}")
    
    # Test danger levels
    print("\n=== Testing Danger Levels ===")
    print(f"Dangerous + Distress: {get_danger_level(True, True)}")
    print(f"Dangerous only: {get_danger_level(True, False)}")
    print(f"Distress only: {get_danger_level(False, True)}")
    print(f"Normal: {get_danger_level(False, False)}")
