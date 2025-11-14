"""Shared event and data models used across TES."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum, auto
from typing import Optional


class EventType(Enum):
    """Event categories produced by detectors."""

    MOTION = auto()
    EMOTION = auto()
    ACTION = auto()
    FALL = auto()


@dataclass
class DetectionScore:
    """Probability scores for a single detection outcome."""

    label: str
    confidence: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")


@dataclass
class DetectionEvent:
    """Normalized detection event consumed by downstream pipeline."""

    event_type: EventType
    label: str
    confidence: float
    timestamp: datetime
    raw: Optional[dict] = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")

    @property
    def is_motion(self) -> bool:
        return self.event_type == EventType.MOTION

    @property
    def is_emotion(self) -> bool:
        return self.event_type == EventType.EMOTION
