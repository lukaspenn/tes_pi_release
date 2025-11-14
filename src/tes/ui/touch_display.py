"""Touchscreen UI placeholder."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List

from rich.console import Console

logger = logging.getLogger(__name__)


@dataclass
class TouchDisplay:
    """Simple console-backed UI to be replaced with actual touchscreen implementation."""

    history_limit: int = 10
    _history: List[str] = field(default_factory=list)
    _console: Console = field(default_factory=Console)

    def show_status(self, message: str) -> None:
        if not message:
            return
        self._history.append(message)
        if len(self._history) > self.history_limit:
            self._history.pop(0)
        logger.info("UI update: %s", message)
        self._render()

    def _render(self) -> None:
        self._console.clear()
        self._console.rule("Third Eye Shield")
        for entry in self._history[-self.history_limit :]:
            self._console.print(f"• {entry}")
