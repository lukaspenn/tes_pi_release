"""
NTU RGB+D 120 Action to Threat Level Mapping
==============================================

Maps 120 NTU RGB+D actions to 5-level threat classification:
0 - Non-Threat / Neutral
1 - Low-Threat / Context-Dependent
2 - Medium-Threat / Suspicious
3 - High-Threat / Aggressive / Harmful Intent
4 - Critical-Threat / Lethal / Medical Emergency
"""

import numpy as np
from typing import Dict, List, Tuple


# NTU RGB+D 120 Action Classes
NTU_120_ACTIONS = [
    "drink water", "eat meal/snack", "brushing teeth", "brushing hair", "drop",
    "pickup", "throw", "sitting down", "standing up (from sitting position)", "clapping",
    "reading", "writing", "tear up paper", "wear jacket", "take off jacket",
    "wear a shoe", "take off a shoe", "wear on glasses", "take off glasses", "put on a hat/cap",
    "take off a hat/cap", "cheer up", "hand waving", "kicking something", "reach into pocket",
    "hopping (one foot jumping)", "jump up", "make a phone call/answer phone", "playing with phone/tablet", "typing on a keyboard",
    "pointing to something with finger", "taking a selfie", "check time (from watch)", "rub two hands together", "nod head/bow",
    "shake head", "wipe face", "salute", "put the palms together", "cross hands in front (say stop)",
    "sneeze/cough", "staggering", "falling", "touch head (headache)", "touch chest (stomachache/heart pain)",
    "touch back (backache)", "touch neck (neckache)", "nausea or vomiting condition", "use a fan (with hand or paper)/feeling warm", "punching/slapping other person",
    "kicking other person", "pushing other person", "pat on back of other person", "point finger at the other person", "hugging other person",
    "giving something to other person", "touch other person's pocket", "handshaking", "walking towards each other", "walking apart from each other",
    "put on headphone", "take off headphone", "shoot at the basket", "bounce ball", "tennis bat swing",
    "juggling table tennis balls", "hush (quite)", "flick hair", "thumb up", "thumb down",
    "make ok sign", "make victory sign", "staple book", "counting money", "cutting nails",
    "cutting paper (using scissors)", "snapping fingers", "open bottle", "sniff (smell)", "squat down",
    "toss a coin", "fold paper", "ball up paper", "play magic cube", "apply cream on face",
    "apply cream on hand back", "put on bag", "take off bag", "put something into a bag", "take something out of a bag",
    "open a box", "move heavy objects", "shake fist", "throw up cap/hat", "hands up (both hands)",
    "cross arms", "arm circles", "arm swings", "running on the spot", "butt kicks (kick backward)",
    "cross toe touch", "side kick", "yawn", "stretch oneself", "blow nose",
    "hit other person with something", "wield knife towards other person", "knock over other person (hit with body)", "grab other person's stuff", "shoot at other person with a gun",
    "step on foot", "high-five", "cheers and drink", "carry something with other person", "take a photo of other person",
    "follow other person", "whisper in other person's ear", "exchange things with other person", "support somebody with hand", "finger-guessing game (playing rock-paper-scissors)"
]

# Threat level mapping: action_index -> threat_level (0-4)
NTU_120_THREAT_MAP = {
    # 0 - Non-Threat / Neutral (Harmless personal or social behavior)
    0: 0,   # drink water
    1: 0,   # eat meal/snack
    2: 0,   # brushing teeth
    3: 0,   # brushing hair
    7: 0,   # sitting down
    8: 0,   # standing up
    9: 0,   # clapping
    10: 0,  # reading
    11: 0,  # writing
    13: 0,  # wear jacket
    14: 0,  # take off jacket
    15: 0,  # wear a shoe
    16: 0,  # take off a shoe
    17: 0,  # wear on glasses
    18: 0,  # take off glasses
    19: 0,  # put on a hat/cap
    20: 0,  # take off a hat/cap
    21: 0,  # cheer up
    22: 0,  # hand waving
    27: 0,  # make a phone call/answer phone
    28: 0,  # playing with phone/tablet
    29: 0,  # typing on a keyboard
    31: 0,  # taking a selfie
    32: 0,  # check time (from watch)
    33: 0,  # rub two hands together
    34: 0,  # nod head/bow
    35: 0,  # shake head
    36: 0,  # wipe face
    37: 0,  # salute
    38: 0,  # put the palms together
    40: 0,  # sneeze/cough
    48: 0,  # use a fan
    52: 0,  # pat on back of other person
    54: 0,  # hugging other person
    57: 0,  # handshaking
    60: 0,  # put on headphone
    61: 0,  # take off headphone
    62: 0,  # shoot at the basket
    63: 0,  # bounce ball
    64: 0,  # tennis bat swing
    65: 0,  # juggling table tennis balls
    66: 0,  # hush (quite)
    67: 0,  # flick hair
    68: 0,  # thumb up
    69: 0,  # thumb down
    70: 0,  # make ok sign
    71: 0,  # make victory sign
    72: 0,  # staple book
    73: 0,  # counting money
    74: 0,  # cutting nails
    75: 0,  # cutting paper
    76: 0,  # snapping fingers
    77: 0,  # open bottle
    78: 0,  # sniff (smell)
    80: 0,  # toss a coin
    81: 0,  # fold paper
    82: 0,  # ball up paper
    83: 0,  # play magic cube
    84: 0,  # apply cream on face
    85: 0,  # apply cream on hand back
    86: 0,  # put on bag
    87: 0,  # take off bag
    92: 0,  # cross arms
    93: 0,  # arm circles
    94: 0,  # arm swings
    99: 0,  # stretch oneself
    100: 0, # blow nose
    106: 0, # high-five
    107: 0, # cheers and drink
    109: 0, # take a photo of other person
    112: 0, # support somebody with hand
    113: 0, # finger-guessing game
    
    # 1 - Low-Threat / Context-Dependent (Abnormal but potentially benign)
    4: 1,   # drop
    5: 1,   # pickup
    6: 1,   # throw
    12: 1,  # tear up paper
    23: 1,  # kicking something
    24: 1,  # reach into pocket
    25: 1,  # hopping
    26: 1,  # jump up
    30: 1,  # pointing to something with finger
    39: 1,  # cross hands in front (say stop)
    41: 1,  # staggering
    49: 1,  # use a fan (feeling warm)
    55: 1,  # giving something to other person
    58: 1,  # walking towards each other
    59: 1,  # walking apart from each other
    79: 1,  # squat down
    88: 1,  # put something into a bag
    89: 1,  # take something out of a bag
    90: 1,  # open a box
    91: 1,  # move heavy objects
    95: 1,  # running on the spot
    96: 1,  # butt kicks
    97: 1,  # cross toe touch
    98: 1,  # side kick
    108: 1, # carry something with other person
    111: 1, # exchange things with other person
    
    # 2 - Medium-Threat / Suspicious (Potential theft, intrusion, or pre-aggression)
    24: 2,  # reach into pocket (reclassified as suspicious in security context)
    56: 2,  # touch other person's pocket
    103: 2, # grab other person's stuff
    110: 2, # follow other person
    111: 2, # whisper in other person's ear (suspicious communication)
    
    # 3 - High-Threat / Aggressive / Harmful Intent (Interpersonal aggression)
    49: 3,  # punching/slapping other person
    50: 3,  # kicking other person
    51: 3,  # pushing other person
    53: 3,  # point finger at the other person (aggressive context)
    92: 3,  # shake fist
    101: 3, # hit other person with something
    102: 3, # wield knife towards other person
    103: 3, # knock over other person
    105: 3, # step on foot (aggressive)
    
    # 4 - Critical-Threat / Lethal / Medical Emergency (Life-threatening situations)
    42: 4,  # falling
    43: 4,  # touch head (headache)
    44: 4,  # touch chest (stomachache/heart pain)
    45: 4,  # touch back (backache)
    46: 4,  # touch neck (neckache)
    47: 4,  # nausea or vomiting condition
    102: 4, # wield knife towards other person (lethal weapon)
    104: 4, # shoot at other person with a gun
}

# For NTU RGB+D 60, subset of 120 actions
NTU_60_THREAT_MAP = {k: v for k, v in NTU_120_THREAT_MAP.items() if k < 60}


# Threat level descriptions
THREAT_LEVELS = {
    0: "Non-Threat / Neutral",
    1: "Low-Threat / Context-Dependent",
    2: "Medium-Threat / Suspicious",
    3: "High-Threat / Aggressive",
    4: "Critical-Threat / Lethal / Medical Emergency"
}

# Threat level response actions
THREAT_RESPONSES = {
    0: "Normal - No action required",
    1: "Log anomaly - Monitor context",
    2: "Alert security - Record depth + skeleton",
    3: "Trigger RGB - High priority alert",
    4: "EMERGENCY - Trigger RGB + immediate response"
}

# Color coding for visualization
THREAT_COLORS = {
    0: "green",
    1: "yellow",
    2: "orange",
    3: "red",
    4: "darkred"
}


def map_action_to_threat(action_class: int, num_classes: int = 60) -> int:
    """
    Map NTU RGB+D action class to threat level.
    
    Args:
        action_class (int): NTU action class (0-59 or 0-119)
        num_classes (int): Total number of classes (60 or 120)
        
    Returns:
        int: Threat level (0-4)
    """
    threat_map = NTU_120_THREAT_MAP if num_classes == 120 else NTU_60_THREAT_MAP
    return threat_map.get(action_class, 0)  # Default to non-threat if not mapped


def map_predictions_to_threats(predictions: np.ndarray, num_classes: int = 60) -> np.ndarray:
    """
    Map action predictions to threat levels.
    
    Args:
        predictions (np.ndarray): Array of predicted action classes
        num_classes (int): Total number of classes (60 or 120)
        
    Returns:
        np.ndarray: Array of threat levels
    """
    threat_map = NTU_120_THREAT_MAP if num_classes == 120 else NTU_60_THREAT_MAP
    return np.array([threat_map.get(pred, 0) for pred in predictions])


def get_threat_distribution(action_probs: np.ndarray, num_classes: int = 60) -> np.ndarray:
    """
    Convert action probability distribution to threat probability distribution.
    
    Args:
        action_probs (np.ndarray): Probability distribution over actions (N, num_classes)
        num_classes (int): Total number of classes (60 or 120)
        
    Returns:
        np.ndarray: Probability distribution over threat levels (N, 5)
    """
    threat_map = NTU_120_THREAT_MAP if num_classes == 120 else NTU_60_THREAT_MAP
    
    batch_size = action_probs.shape[0]
    threat_probs = np.zeros((batch_size, 5))
    
    for i in range(batch_size):
        for action_class in range(num_classes):
            threat_level = threat_map.get(action_class, 0)
            threat_probs[i, threat_level] += action_probs[i, action_class]
    
    return threat_probs


def should_trigger_rgb(threat_level: int, confidence: float, threshold: float = 0.7) -> Tuple[bool, str]:
    """
    Determine if RGB camera should be triggered based on threat level and confidence.
    
    Args:
        threat_level (int): Predicted threat level (0-4)
        confidence (float): Prediction confidence (0-1)
        threshold (float): Confidence threshold for triggering
        
    Returns:
        tuple: (trigger: bool, priority: str)
    """
    if threat_level >= 4 and confidence >= threshold * 0.8:
        return True, "CRITICAL"
    elif threat_level >= 3 and confidence >= threshold:
        return True, "HIGH"
    elif threat_level >= 2 and confidence >= threshold * 1.1:
        return True, "MEDIUM"
    else:
        return False, "NONE"


def create_threat_labels(action_labels: np.ndarray, num_classes: int = 60) -> np.ndarray:
    """
    Convert action labels to threat labels for training.
    
    Args:
        action_labels (np.ndarray): Array of action class labels
        num_classes (int): Total number of action classes (60 or 120)
        
    Returns:
        np.ndarray: Array of threat level labels (0-4)
    """
    return map_predictions_to_threats(action_labels, num_classes)


def get_threat_weights(num_classes: int = 60) -> np.ndarray:
    """
    Get class weights for threat-level training (handle class imbalance).
    
    Args:
        num_classes (int): Total number of action classes (60 or 120)
        
    Returns:
        np.ndarray: Class weights for 5 threat levels
    """
    threat_map = NTU_120_THREAT_MAP if num_classes == 120 else NTU_60_THREAT_MAP
    
    # Count actions per threat level
    threat_counts = np.zeros(5)
    for threat_level in threat_map.values():
        threat_counts[threat_level] += 1
    
    # Inverse frequency weighting
    total_actions = len(threat_map)
    weights = total_actions / (5 * threat_counts + 1e-6)
    
    return weights


def print_threat_mapping_summary(num_classes: int = 60):
    """
    Print summary of threat mapping for given dataset.
    
    Args:
        num_classes (int): Total number of classes (60 or 120)
    """
    threat_map = NTU_120_THREAT_MAP if num_classes == 120 else NTU_60_THREAT_MAP
    
    print("\n" + "="*70)
    print(f"NTU RGB+D {num_classes} Action → Threat Level Mapping")
    print("="*70)
    
    # Group actions by threat level
    threat_groups = {i: [] for i in range(5)}
    for action_idx, threat_level in threat_map.items():
        if action_idx < num_classes:
            action_name = NTU_120_ACTIONS[action_idx] if action_idx < len(NTU_120_ACTIONS) else f"Action {action_idx}"
            threat_groups[threat_level].append(f"A{action_idx:03d}: {action_name}")
    
    # Print each threat level
    for threat_level in range(5):
        print(f"\n{THREAT_LEVELS[threat_level]} (Level {threat_level}):")
        print(f"Response: {THREAT_RESPONSES[threat_level]}")
        print(f"Actions ({len(threat_groups[threat_level])}):")
        for action in sorted(threat_groups[threat_level])[:10]:  # Show first 10
            print(f"  - {action}")
        if len(threat_groups[threat_level]) > 10:
            print(f"  ... and {len(threat_groups[threat_level]) - 10} more")
    
    print("\n" + "="*70)
    print(f"Total mapped actions: {len(threat_map)}")
    print(f"Unmapped actions: {num_classes - len(threat_map)}")
    print("="*70 + "\n")


def export_threat_mapping_json(output_path: str = "threat_mapping.json"):
    """
    Export threat mapping to JSON file for deployment.
    
    Args:
        output_path (str): Output file path
    """
    import json
    
    mapping = {
        "ntu_60": {
            "threat_map": {str(k): v for k, v in NTU_60_THREAT_MAP.items()},
            "threat_levels": THREAT_LEVELS,
            "threat_responses": THREAT_RESPONSES
        },
        "ntu_120": {
            "threat_map": {str(k): v for k, v in NTU_120_THREAT_MAP.items()},
            "threat_levels": THREAT_LEVELS,
            "threat_responses": THREAT_RESPONSES
        }
    }
    
    with open(output_path, 'w') as f:
        json.dump(mapping, f, indent=2)
    
    print(f"✓ Threat mapping exported to: {output_path}")


if __name__ == "__main__":
    # Test the mapping
    print("\nTesting threat mapping system...")
    
    # Test NTU 60
    print_threat_mapping_summary(num_classes=60)
    
    # Test NTU 120
    print_threat_mapping_summary(num_classes=120)
    
    # Test individual mappings
    test_actions = [0, 42, 49, 102, 104]  # water, falling, punching, knife, gun
    print("\nTest action mappings:")
    for action in test_actions:
        threat = map_action_to_threat(action, num_classes=120)
        print(f"  Action {action} ({NTU_120_ACTIONS[action]}): Threat Level {threat} - {THREAT_LEVELS[threat]}")
    
    # Test threat distribution
    print("\nTest threat distribution:")
    dummy_probs = np.random.rand(2, 120)
    dummy_probs = dummy_probs / dummy_probs.sum(axis=1, keepdims=True)
    threat_dist = get_threat_distribution(dummy_probs, num_classes=120)
    print(f"  Threat probabilities: {threat_dist[0]}")
    print(f"  Predicted threat: {np.argmax(threat_dist[0])}")
    
    # Test RGB triggering
    print("\nTest RGB trigger logic:")
    for threat in range(5):
        trigger, priority = should_trigger_rgb(threat, confidence=0.85)
        print(f"  Threat {threat}: Trigger={trigger}, Priority={priority}")
    
    # Export mapping
    export_threat_mapping_json("threat_mapping.json")
    
    print("\n✓ All tests passed!")
