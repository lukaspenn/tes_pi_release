"""
Multi-Modal Fusion Module
==========================

Combines emotion detection and action classification events
to generate comprehensive threat assessments for elderly monitoring.

Fusion Rules:
- Emotion (distress/happy/neutral) × Action (normal/suspicious/fall/aggressive)
- Priority scoring: EMERGENCY > URGENT > WARNING > NORMAL
- Context generation for LLM compassionate responses
"""

from typing import Optional, Dict, List
from datetime import datetime
from enum import Enum
from dataclasses import dataclass


class FusionPriority(Enum):
    """Priority levels for fused detection events."""
    NORMAL = 0
    WARNING = 1
    URGENT = 2
    EMERGENCY = 3


@dataclass
class FusedEvent:
    """
    Combined detection event from multiple modalities.
    
    Attributes:
        priority: Overall priority level
        emotion_label: Detected emotion (distress/happy/neutral)
        emotion_confidence: Emotion detection confidence
        action_label: Detected action name
        action_confidence: Action detection confidence
        threat_level: Action threat level (0-4)
        context: Human-readable description for LLM
        trigger_rgb: Whether to trigger RGB recording
        llm_prompt_template: Template for LLM compassionate response
        timestamp: Event timestamp
        raw: Raw detection data
    """
    priority: FusionPriority
    emotion_label: str
    emotion_confidence: float
    action_label: str
    action_confidence: float
    threat_level: int
    context: str
    trigger_rgb: bool
    llm_prompt_template: str
    timestamp: datetime
    raw: Dict


class MultiModalFusion:
    """
    Fuses emotion and action detection events with intelligent priority scoring.
    
    Fusion Matrix (Emotion × Action):
    
    | Emotion   | Action: Normal | Action: Suspicious | Action: Fall | Action: Aggressive |
    |-----------|----------------|--------------------|--------------|--------------------|
    | Distress  | WARNING        | URGENT             | EMERGENCY    | EMERGENCY          |
    | Happy     | NORMAL         | WARNING            | EMERGENCY    | URGENT             |
    | Neutral   | NORMAL         | WARNING            | EMERGENCY    | URGENT             |
    """
    
    def __init__(
        self,
        emotion_weight: float = 0.6,
        action_weight: float = 0.4,
        confidence_threshold: float = 0.6
    ):
        """
        Initialize multi-modal fusion.
        
        Args:
            emotion_weight: Weight for emotion detection (0-1)
            action_weight: Weight for action classification (0-1)
            confidence_threshold: Minimum confidence for fusion
        """
        self.emotion_weight = emotion_weight
        self.action_weight = action_weight
        self.confidence_threshold = confidence_threshold
        
        # Fusion rules matrix
        self._init_fusion_rules()
        
        # LLM prompt templates
        self._init_llm_templates()
    
    def _init_fusion_rules(self):
        """
        Initialize fusion priority matrix.
        
        Rules based on TES elderly monitoring use case:
        - Falls are ALWAYS emergency regardless of emotion
        - Distress + any negative action = escalate priority
        - Happy + normal activity = maintain engagement
        - Neutral requires context checking
        """
        self.fusion_matrix = {
            # (emotion_label, threat_level) -> priority
            ('distress', 0): FusionPriority.WARNING,   # Distress + normal activity
            ('distress', 1): FusionPriority.WARNING,   # Distress + low threat
            ('distress', 2): FusionPriority.URGENT,    # Distress + suspicious
            ('distress', 3): FusionPriority.EMERGENCY, # Distress + aggressive
            ('distress', 4): FusionPriority.EMERGENCY, # Distress + fall/medical
            
            ('happy', 0): FusionPriority.NORMAL,       # Happy + normal
            ('happy', 1): FusionPriority.NORMAL,       # Happy + low threat
            ('happy', 2): FusionPriority.WARNING,      # Happy + suspicious (unusual)
            ('happy', 3): FusionPriority.URGENT,       # Happy + aggressive (manic?)
            ('happy', 4): FusionPriority.EMERGENCY,    # Happy + fall (unexpected)
            
            ('neutral', 0): FusionPriority.NORMAL,     # Neutral + normal
            ('neutral', 1): FusionPriority.NORMAL,     # Neutral + low threat
            ('neutral', 2): FusionPriority.WARNING,    # Neutral + suspicious
            ('neutral', 3): FusionPriority.URGENT,     # Neutral + aggressive
            ('neutral', 4): FusionPriority.EMERGENCY,  # Neutral + fall
        }
    
    def _init_llm_templates(self):
        """Initialize LLM prompt templates for compassionate responses."""
        self.llm_templates = {
            # EMERGENCY templates (immediate assistance needed)
            (FusionPriority.EMERGENCY, 'distress', 'fall'): (
                "ALERT: I detected a fall and you seem distressed. "
                "Are you hurt? Stay still, I'm calling for help right now!"
            ),
            (FusionPriority.EMERGENCY, 'distress', 'aggressive'): (
                "ALERT: I see aggressive behavior and you appear distressed. "
                "Are you safe? Do you need immediate assistance?"
            ),
            (FusionPriority.EMERGENCY, 'happy', 'fall'): (
                "ALERT: I detected a fall! Even though you seem okay emotionally, "
                "please tell me if you're hurt. I'm notifying emergency contacts."
            ),
            (FusionPriority.EMERGENCY, 'neutral', 'fall'): (
                "ALERT: Fall detected! Are you okay? Can you move? "
                "I'm calling for help immediately."
            ),
            
            # URGENT templates (attention needed soon)
            (FusionPriority.URGENT, 'distress', 'suspicious'): (
                "I notice you seem distressed and are doing something unusual. "
                "Is everything alright? Can I help you with something?"
            ),
            (FusionPriority.URGENT, 'distress', 'normal'): (
                "You seem troubled today. Would you like to talk about it? "
                "I'm here to listen, or I can call someone for you."
            ),
            (FusionPriority.URGENT, 'happy', 'aggressive'): (
                "I see a lot of energetic movement! Are you feeling okay? "
                "Let me know if you need anything."
            ),
            (FusionPriority.URGENT, 'neutral', 'aggressive'): (
                "I detected some forceful movements. Is everything alright? "
                "Do you need any assistance?"
            ),
            
            # WARNING templates (monitor situation)
            (FusionPriority.WARNING, 'distress', 'normal'): (
                "You look a bit down today. Is there anything on your mind? "
                "Would you like me to call a family member or friend?"
            ),
            (FusionPriority.WARNING, 'happy', 'suspicious'): (
                "You seem to be in good spirits! What are you working on? "
                "Let me know if you need any help."
            ),
            (FusionPriority.WARNING, 'neutral', 'suspicious'): (
                "I noticed some unusual activity. Everything okay? "
                "Just checking in to make sure you're comfortable."
            ),
            
            # NORMAL templates (maintain engagement)
            (FusionPriority.NORMAL, 'happy', 'normal'): (
                "You look happy today! That's wonderful to see. "
                "What's making you smile? I'd love to hear about it!"
            ),
            (FusionPriority.NORMAL, 'neutral', 'normal'): (
                "How are you feeling today? Everything going well? "
                "I'm here if you want to chat or need anything."
            ),
        }
        
        # Default template for unmatched combinations
        self.default_template = (
            "I'm checking in on you. How are you feeling? "
            "Is there anything I can help you with?"
        )
    
    def fuse(
        self,
        emotion_event: Optional[object],
        action_event: Optional[object]
    ) -> Optional[FusedEvent]:
        """
        Fuse emotion and action detection events.
        
        Args:
            emotion_event: EmotionDetector event (or None)
            action_event: ActionDetector event (or None)
        
        Returns:
            FusedEvent or None if both inputs are None or confidence too low
        """
        # Handle missing events
        if emotion_event is None and action_event is None:
            return None
        
        # Extract emotion data
        if emotion_event:
            emotion_label = getattr(emotion_event, 'label', 'neutral')
            emotion_confidence = getattr(emotion_event, 'confidence', 0.0)
        else:
            emotion_label = 'neutral'
            emotion_confidence = 0.5
        
        # Extract action data
        if action_event:
            action_label = getattr(action_event, 'label', 'normal')
            action_confidence = getattr(action_event, 'confidence', 0.0)
            action_raw = getattr(action_event, 'raw', {})
            threat_level = action_raw.get('threat_level', 0)
            trigger_rgb_action = action_raw.get('trigger_rgb', False)
        else:
            action_label = 'normal'
            action_confidence = 0.5
            threat_level = 0
            trigger_rgb_action = False
        
        # Compute combined confidence
        combined_confidence = (
            self.emotion_weight * emotion_confidence +
            self.action_weight * action_confidence
        )
        
        # Skip if confidence too low
        if combined_confidence < self.confidence_threshold:
            return None
        
        # Lookup fusion priority
        fusion_key = (emotion_label, threat_level)
        priority = self.fusion_matrix.get(fusion_key, FusionPriority.NORMAL)
        
        # Determine RGB trigger (either detector can trigger)
        trigger_rgb = trigger_rgb_action or (priority in [FusionPriority.URGENT, FusionPriority.EMERGENCY])
        
        # Generate context description
        context = self._generate_context(
            emotion_label, emotion_confidence,
            action_label, action_confidence,
            threat_level, priority
        )
        
        # Get LLM prompt template
        llm_template = self._get_llm_template(priority, emotion_label, action_label, threat_level)
        
        # Create fused event
        fused = FusedEvent(
            priority=priority,
            emotion_label=emotion_label,
            emotion_confidence=emotion_confidence,
            action_label=action_label,
            action_confidence=action_confidence,
            threat_level=threat_level,
            context=context,
            trigger_rgb=trigger_rgb,
            llm_prompt_template=llm_template,
            timestamp=datetime.now(),
            raw={
                'emotion_event': emotion_event,
                'action_event': action_event,
                'combined_confidence': combined_confidence,
                'fusion_key': fusion_key
            }
        )
        
        return fused
    
    def _generate_context(
        self,
        emotion: str,
        emotion_conf: float,
        action: str,
        action_conf: float,
        threat_level: int,
        priority: FusionPriority
    ) -> str:
        """Generate human-readable context description."""
        threat_names = ["normal", "unusual", "suspicious", "aggressive", "emergency"]
        threat_name = threat_names[min(threat_level, 4)]
        
        context = (
            f"Detected {emotion} emotion ({emotion_conf*100:.0f}% confidence) "
            f"with {action} action ({action_conf*100:.0f}% confidence). "
            f"Threat level: {threat_name}. Priority: {priority.name}."
        )
        
        return context
    
    def _get_llm_template(
        self,
        priority: FusionPriority,
        emotion: str,
        action: str,
        threat_level: int
    ) -> str:
        """Get appropriate LLM prompt template."""
        # Try exact match first
        template_key = (priority, emotion, action)
        if template_key in self.llm_templates:
            return self.llm_templates[template_key]
        
        # Try action-based categories
        action_category = self._categorize_action(threat_level)
        template_key_cat = (priority, emotion, action_category)
        if template_key_cat in self.llm_templates:
            return self.llm_templates[template_key_cat]
        
        # Try priority + emotion only
        for key, template in self.llm_templates.items():
            if key[0] == priority and key[1] == emotion:
                return template
        
        # Default fallback
        return self.default_template
    
    def _categorize_action(self, threat_level: int) -> str:
        """Categorize action by threat level."""
        if threat_level == 0:
            return 'normal'
        elif threat_level == 1:
            return 'normal'
        elif threat_level == 2:
            return 'suspicious'
        elif threat_level == 3:
            return 'aggressive'
        else:  # threat_level == 4
            return 'fall'
    
    def get_priority_description(self, priority: FusionPriority) -> str:
        """Get human-readable priority description."""
        descriptions = {
            FusionPriority.NORMAL: "Normal - routine monitoring",
            FusionPriority.WARNING: "Warning - increased attention needed",
            FusionPriority.URGENT: "Urgent - prompt intervention recommended",
            FusionPriority.EMERGENCY: "Emergency - immediate action required"
        }
        return descriptions[priority]


# Testing function
def test_multi_modal_fusion():
    """Test fusion with various emotion + action combinations."""
    from dataclasses import dataclass
    from enum import Enum
    
    # Mock event types
    class EventType(Enum):
        EMOTION = "emotion"
        ACTION = "action"
    
    @dataclass
    class MockEvent:
        event_type: EventType
        label: str
        confidence: float
        raw: Dict
    
    print("\n" + "="*70)
    print("Testing Multi-Modal Fusion")
    print("="*70 + "\n")
    
    # Initialize fusion
    fusion = MultiModalFusion()
    
    # Test scenarios
    scenarios = [
        ("Distress + Fall", "distress", 0.85, "falling", 0.90, 4),
        ("Happy + Normal", "happy", 0.80, "walking", 0.75, 0),
        ("Distress + Suspicious", "distress", 0.70, "reaching into pocket", 0.65, 2),
        ("Neutral + Aggressive", "neutral", 0.65, "punching", 0.80, 3),
    ]
    
    for scenario_name, emotion, e_conf, action, a_conf, threat in scenarios:
        print(f"\n{'='*70}")
        print(f"Scenario: {scenario_name}")
        print(f"{'='*70}")
        
        # Create mock events
        emotion_event = MockEvent(
            event_type=EventType.EMOTION,
            label=emotion,
            confidence=e_conf,
            raw={}
        )
        
        action_event = MockEvent(
            event_type=EventType.ACTION,
            label=action,
            confidence=a_conf,
            raw={'threat_level': threat, 'trigger_rgb': threat >= 3}
        )
        
        # Fuse events
        fused = fusion.fuse(emotion_event, action_event)
        
        if fused:
            print(f"\n[Fusion Result]")
            print(f"  Priority: {fused.priority.name} ({fusion.get_priority_description(fused.priority)})")
            print(f"  Context: {fused.context}")
            print(f"  Trigger RGB: {'YES' if fused.trigger_rgb else 'NO'}")
            print(f"\n[LLM Prompt Template]")
            print(f"  {fused.llm_prompt_template}")
        else:
            print("[No fusion result - confidence too low]")
    
    print("\n" + "="*70)
    print("Test Complete")
    print("="*70 + "\n")


if __name__ == "__main__":
    test_multi_modal_fusion()
