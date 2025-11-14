"""Utility classes for tracking sustained events and cooldowns."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional


@dataclass
class SustainedEventTimer:
    """Tracks how long a condition stays active."""

    threshold: timedelta
    _start: Optional[datetime] = field(default=None, init=False)

    def reset(self) -> None:
        self._start = None

    def update(self, is_active: bool, timestamp: Optional[datetime] = None) -> bool:
        """Update timer state and report whether threshold is met."""
        now = timestamp or datetime.utcnow()
        if not is_active:
            self.reset()
            return False
        if self._start is None:
            self._start = now
            return False
        return now - self._start >= self.threshold


@dataclass
class CooldownTimer:
    """Enforces a minimum interval between triggers."""

    cooldown: timedelta
    _last_trigger: Optional[datetime] = field(default=None, init=False)

    def ready(self, timestamp: Optional[datetime] = None) -> bool:
        now = timestamp or datetime.utcnow()
        if self._last_trigger is None:
            return True
        return (now - self._last_trigger) >= self.cooldown

    def mark_triggered(self, timestamp: Optional[datetime] = None) -> None:
        self._last_trigger = timestamp or datetime.utcnow()
