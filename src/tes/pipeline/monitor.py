"""Event monitoring orchestrator with multi-modal fusion."""
from __future__ import annotations

import asyncio
import logging
from datetime import timedelta
from typing import Optional
from pathlib import Path

from tes.camera.realsense_stream import BaseCameraStream
from tes.config import TesSettings
from tes.core.events import DetectionEvent, EventType
from tes.core.timers import CooldownTimer, SustainedEventTimer
from tes.detection.emotion_detector import EmotionDetector
from tes.detection.motion_detector import MotionDetector
from tes.integrations.deepseek_client import DeepSeekClient
from tes.integrations.tts_engine import SpeechSynthesizer
from tes.ui.touch_display import TouchDisplay

# NEW: Import action detection and fusion
try:
    from tes.detection.action_detector import ActionDetector
    from tes.pipeline.fusion import MultiModalFusion, FusionPriority
    ACTION_DETECTION_AVAILABLE = True
except ImportError:
    ACTION_DETECTION_AVAILABLE = False
    import warnings
    warnings.warn("Action detection not available - using emotion/motion only")

logger = logging.getLogger(__name__)


class MonitorPipeline:
    """Coordinates camera frames, detectors, multi-modal fusion, and downstream integrations."""

    def __init__(
        self,
        settings: TesSettings,
        motion_detector: MotionDetector,
        emotion_detector: EmotionDetector,
        speech: SpeechSynthesizer,
        deepseek: DeepSeekClient,
        ui: TouchDisplay,
        action_detector: Optional['ActionDetector'] = None,  # NEW: Optional action detector
        enable_fusion: bool = True,  # NEW: Enable multi-modal fusion
    ) -> None:
        self._settings = settings
        self._motion_detector = motion_detector
        self._emotion_detector = emotion_detector
        self._action_detector = action_detector  # NEW
        self._speech = speech
        self._deepseek = deepseek
        self._ui = ui
        
        # Initialize fusion if action detection available
        self._enable_fusion = enable_fusion and action_detector is not None  # NEW
        if self._enable_fusion and ACTION_DETECTION_AVAILABLE:
            self._fusion = MultiModalFusion(
                emotion_weight=0.6,
                action_weight=0.4,
                confidence_threshold=0.6
            )
            logger.info("Multi-modal fusion enabled (emotion + action)")
        else:
            self._fusion = None
            logger.info("Multi-modal fusion disabled (emotion/motion only)")
        
        sustain = timedelta(seconds=settings.thresholds.sustain_seconds)
        cooldown = timedelta(seconds=settings.thresholds.cooldown_seconds)
        self._motion_timer = SustainedEventTimer(sustain)
        self._emotion_timer = SustainedEventTimer(sustain)
        self._action_timer = SustainedEventTimer(sustain)  # NEW: Action event timer
        
        # Emergency cooldown (shorter for critical events)
        emergency_cooldown = timedelta(seconds=2.0)  # NEW: 2 seconds for falls/emergencies
        self._cooldown_timer = CooldownTimer(cooldown)
        self._emergency_cooldown = CooldownTimer(emergency_cooldown)  # NEW
        
        self._lock = asyncio.Lock()

    async def process_frame(self, frame) -> None:
        """
        Process a single camera frame through detectors and fusion pipeline.
        
        If action detection and fusion are enabled:
        - Runs emotion + action detection
        - Fuses results with priority-based logic
        - Handles events based on fusion priority (EMERGENCY, URGENT, etc.)
        
        If action detection unavailable (fallback mode):
        - Runs emotion + motion detection only
        - Uses legacy separate event handling
        """
        if self._enable_fusion and self._action_detector is not None:
            # FUSION MODE: Use action detector + multi-modal fusion
            emotion_event = self._emotion_detector.analyze(frame)
            action_event = self._action_detector.analyze(frame)
            
            # Fuse the events
            if emotion_event and action_event:
                fused_event = self._fusion.fuse(emotion_event, action_event)
                if fused_event is not None:
                    await self._handle_fused_event(fused_event)
            
        else:
            # LEGACY MODE: Use motion detector + separate handling
            motion_event = self._motion_detector.analyze(frame)
            emotion_event = self._emotion_detector.analyze(frame)
            events = [event for event in (motion_event, emotion_event) if event]
            await asyncio.gather(*(self._handle_event(event) for event in events))

    async def _handle_fused_event(self, fused_event) -> None:
        """
        Handle a fused multi-modal event based on priority level.
        
        Priority levels:
        - EMERGENCY: Immediate action (falls, medical emergencies)
        - URGENT: Prompt intervention (distress + suspicious activity)
        - WARNING: Monitor situation (neutral + aggressive movements)
        - NORMAL: Routine engagement (happy, routine activities)
        """
        # Determine which timer to use based on priority
        if fused_event.priority == FusionPriority.EMERGENCY:
            timer = self._action_timer
            cooldown = self._emergency_cooldown
        elif fused_event.priority == FusionPriority.URGENT:
            timer = self._emotion_timer
            cooldown = self._cooldown_timer
        elif fused_event.priority == FusionPriority.WARNING:
            timer = self._action_timer
            cooldown = self._cooldown_timer
        else:  # NORMAL
            timer = self._emotion_timer
            cooldown = self._cooldown_timer
        
        # Check if event is sustained
        is_sustained = timer.update(True, fused_event.timestamp)
        if not is_sustained:
            return
        
        async with self._lock:
            # Check cooldown
            if not cooldown.ready(fused_event.timestamp):
                return
            
            # Use the fusion LLM prompt template
            message = fused_event.llm_prompt_template
            
            logger.info(
                "Triggering fused event escalation priority=%s emotion=%s action=%s threat=%s",
                fused_event.priority.name,
                fused_event.emotion_label,
                fused_event.action_label,
                fused_event.threat_level
            )
            
            # Show status on UI
            status_msg = f"{fused_event.priority.name}: {fused_event.emotion_label} + {fused_event.action_label}"
            self._ui.show_status(status_msg)
            
            # Generate LLM response
            reply = await self._deepseek.generate_reply(
                message,
                additional_context={
                    "priority": fused_event.priority.name,
                    "emotion": fused_event.emotion_label,
                    "action": fused_event.action_label,
                    "threat_level": fused_event.threat_level,
                    "trigger_rgb": fused_event.should_trigger_rgb
                }
            )
            
            # Speak and display response
            await asyncio.to_thread(self._speech.speak, reply)
            self._ui.show_status(reply)
            
            # Mark cooldown
            cooldown.mark_triggered(fused_event.timestamp)

    async def _handle_event(self, event: DetectionEvent) -> None:
        timer = self._motion_timer if event.is_motion else self._emotion_timer
        is_sustained = timer.update(True, event.timestamp)
        if not is_sustained:
            return
        async with self._lock:
            if not self._cooldown_timer.ready(event.timestamp):
                return
            message = self._format_message(event)
            logger.info("Triggering DeepSeek escalation label=%s", event.label)
            self._ui.show_status(f"Escalating {event.event_type.name.lower()} event: {event.label}")
            reply = await self._deepseek.generate_reply(message, additional_context={"event": event.label})
            await asyncio.to_thread(self._speech.speak, reply)
            self._ui.show_status(reply)
            self._cooldown_timer.mark_triggered(event.timestamp)

    async def run(self, camera: BaseCameraStream, limit: Optional[int] = None) -> None:
        """Continuously read frames from the camera until limit (for tests) or forever."""

        try:
            count = 0
            for frame in camera.frames():
                await self.process_frame(frame)
                count += 1
                if limit and count >= limit:
                    break
        finally:
            camera.close()

    def _format_message(self, event: DetectionEvent) -> str:
        if event.event_type == EventType.MOTION:
            return "Fall detected. Please provide an empathetic response for reassurance."
        if event.event_type == EventType.EMOTION:
            return "The person appears sad. Offer comforting words and ask if they need assistance."
        return "Provide a caring check-in with the resident."
