"""Speech synthesis adapters."""
from __future__ import annotations

import importlib
import logging
import tempfile
from pathlib import Path

from tes.config import SpeechSettings

logger = logging.getLogger(__name__)


class SpeechSynthesizer:
    """Unified TTS facade supporting pyttsx3 and gTTS."""

    def __init__(self, settings: SpeechSettings) -> None:
        self._settings = settings
        self._engine = None
        self._backend = settings.backend.lower()
        if self._backend == "pyttsx3":
            self._engine = self._load_pyttsx3()
        elif self._backend == "gtts":
            self._engine = self._load_gtts()
        else:
            raise ValueError(f"Unsupported speech backend: {settings.backend}")

    def speak(self, text: str) -> None:
        if not text:
            return
        if self._backend == "pyttsx3":
            self._speak_pyttsx3(text)
        elif self._backend == "gtts":
            self._speak_gtts(text)

    def close(self) -> None:
        if self._backend == "pyttsx3" and self._engine:
            self._engine.stop()

    def _load_pyttsx3(self):  # pragma: no cover - optional dependency
        module = importlib.import_module("pyttsx3")
        engine = module.init()
        if self._settings.voice_name:
            for voice in engine.getProperty("voices"):
                if voice.name == self._settings.voice_name:
                    engine.setProperty("voice", voice.id)
                    break
        if self._settings.rate:
            engine.setProperty("rate", self._settings.rate)
        logger.info("pyttsx3 speech engine ready")
        return engine

    def _speak_pyttsx3(self, text: str) -> None:  # pragma: no cover
        assert self._engine is not None
        self._engine.say(text)
        self._engine.runAndWait()

    def _load_gtts(self):  # pragma: no cover - optional dependency
        module = importlib.import_module("gtts")
        logger.info("gTTS speech engine ready")
        return module.gTTS

    def _speak_gtts(self, text: str) -> None:  # pragma: no cover
        GTTS = self._engine
        assert GTTS is not None
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as fp:
            tmp_path = Path(fp.name)
        tts = GTTS(text=text, lang="en")
        tts.save(tmp_path.as_posix())
        try:
            from playsound import playsound  # type: ignore

            playsound(tmp_path.as_posix())
        finally:
            tmp_path.unlink(missing_ok=True)
