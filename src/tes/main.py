"""Application entrypoint for Third Eye Shield."""
from __future__ import annotations

import argparse
import asyncio
import logging
import signal
from contextlib import suppress

from tes.camera.realsense_stream import build_camera
from tes.config import TesSettings, load_settings
from tes.detection.emotion_detector import EmotionDetector
from tes.detection.motion_detector import MotionDetector
from tes.integrations.deepseek_client import DeepSeekClient
from tes.integrations.tts_engine import SpeechSynthesizer
from tes.pipeline.monitor import MonitorPipeline
from tes.ui.touch_display import TouchDisplay

_LOG_FORMAT = "[%(asctime)s] %(levelname)s %(name)s: %(message)s"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Third Eye Shield monitoring service")
    parser.add_argument("--mock-camera", action="store_true", help="Use synthetic camera frames")
    parser.add_argument("--log-level", default="INFO", help="Logging level (DEBUG, INFO, WARNING, ERROR)")
    parser.add_argument("--frames", type=int, help="Process a fixed number of frames (useful for tests)")
    return parser.parse_args()


async def run_async(settings: TesSettings, use_mock_camera: bool, frame_limit: int | None) -> None:
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ui = TouchDisplay()
    speech = SpeechSynthesizer(settings.speech)
    motion_detector = MotionDetector()
    emotion_detector = EmotionDetector()
    deepseek = DeepSeekClient(settings.api)
    camera = build_camera(
        use_mock=use_mock_camera or settings.camera.use_mock,
        width=settings.camera.frame_width,
        height=settings.camera.frame_height,
        fps=settings.camera.fps,
        serial=settings.camera.serial_number,
    )
    pipeline = MonitorPipeline(settings, motion_detector, emotion_detector, speech, deepseek, ui)
    ui.show_status("TES monitoring started")

    stop_event = asyncio.Event()

    def _handle_stop(*_: object) -> None:
        ui.show_status("Shutting down TES...")
        stop_event.set()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with suppress(NotImplementedError):
            loop.add_signal_handler(sig, _handle_stop)

    run_task = asyncio.create_task(pipeline.run(camera, limit=frame_limit))
    run_task.add_done_callback(lambda _: stop_event.set())

    try:
        await stop_event.wait()
    finally:
        run_task.cancel()
        with suppress(asyncio.CancelledError):
            await run_task
        motion_detector.close()
        await deepseek.aclose()
        speech.close()
        ui.show_status("TES stopped")


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO), format=_LOG_FORMAT)
    settings = load_settings()
    try:
        asyncio.run(run_async(settings, args.mock_camera, args.frames))
    except KeyboardInterrupt:
        logging.info("Interrupted by user")


if __name__ == "__main__":
    main()
