"""Application configuration management."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class ApiSettings:
    """Settings related to OpenRouter/DeepSeek API usage."""

    api_key: str
    model: str = "deepseek-chat"
    base_url: str = "https://openrouter.ai/api/v1"
    timeout_seconds: float = 20.0

    def __post_init__(self) -> None:
        if not self.api_key:
            raise ValueError("TES_OPENROUTER_API_KEY is required for DeepSeek integration")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")


@dataclass
class RuntimeThresholds:
    """Thresholds controlling event escalation behaviour."""

    sustain_seconds: float = 10.0
    cooldown_seconds: float = 30.0

    def __post_init__(self) -> None:
        if self.sustain_seconds <= 0:
            raise ValueError("sustain_seconds must be positive")
        if self.cooldown_seconds <= 0:
            raise ValueError("cooldown_seconds must be positive")


@dataclass
class SpeechSettings:
    """Speech output configuration."""

    backend: str = "pyttsx3"
    voice_name: Optional[str] = None
    rate: Optional[int] = None


@dataclass
class CameraSettings:
    """Camera source configuration."""

    use_mock: bool = False
    serial_number: Optional[str] = None
    frame_width: int = 640
    frame_height: int = 480
    fps: int = 30

    def __post_init__(self) -> None:
        if self.frame_width <= 0 or self.frame_height <= 0:
            raise ValueError("frame dimensions must be positive")
        if self.fps <= 0:
            raise ValueError("fps must be positive")


@dataclass
class TesSettings:
    """Top-level settings container for TES."""

    api: ApiSettings
    thresholds: RuntimeThresholds
    speech: SpeechSettings
    camera: CameraSettings
    data_path: Path = Path("./data")

    def __post_init__(self) -> None:
        self.data_path = self.data_path.expanduser().resolve()


def load_settings(env: Optional[dict[str, str]] = None) -> TesSettings:
    """Load TES settings from the environment.

    Args:
        env: Optional override mapping for environment variables (useful in tests).

    Returns:
        Populated :class:`TesSettings` instance.
    """

    source = env if env is not None else os.environ

    api = ApiSettings(
        api_key=source.get("TES_OPENROUTER_API_KEY", ""),
        model=source.get("TES_DEEPSEEK_MODEL", "deepseek-chat"),
        base_url=source.get("TES_OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        timeout_seconds=float(source.get("TES_API_TIMEOUT", 20)),
    )

    thresholds = RuntimeThresholds(
        sustain_seconds=float(source.get("TES_SUSTAIN_THRESHOLD", 10)),
        cooldown_seconds=float(source.get("TES_EVENT_COOLDOWN", 30)),
    )

    speech = SpeechSettings(
        backend=source.get("TES_SPEECH_BACKEND", "pyttsx3"),
        voice_name=source.get("TES_SPEECH_VOICE"),
        rate=int(source["TES_SPEECH_RATE"]) if "TES_SPEECH_RATE" in source else None,
    )

    camera = CameraSettings(
        use_mock=source.get("TES_USE_MOCK_CAMERA", "false").lower() in {"1", "true", "yes"},
        serial_number=source.get("TES_REALSENSE_SERIAL"),
        frame_width=int(source.get("TES_CAMERA_WIDTH", 640)),
        frame_height=int(source.get("TES_CAMERA_HEIGHT", 480)),
        fps=int(source.get("TES_CAMERA_FPS", 30)),
    )

    settings = TesSettings(api=api, thresholds=thresholds, speech=speech, camera=camera)
    settings.data_path.mkdir(parents=True, exist_ok=True)
    return settings
