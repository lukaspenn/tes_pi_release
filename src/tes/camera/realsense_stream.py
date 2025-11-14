"""Intel RealSense D455 camera stream utilities."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Generator, Optional

import numpy as np

try:  # pragma: no cover - hardware-only dependency
    import pyrealsense2 as rs  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - runtime fallback
    rs = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)


@dataclass
class FrameBundle:
    """Container for aligned RGB and depth frames.
    
    Args:
        color: RGB frame (H, W, 3)
        depth: Depth frame (H, W) or None for RGB-only cameras
        timestamp: Frame capture timestamp
    """

    color: np.ndarray
    depth: Optional[np.ndarray]
    timestamp: float


class BaseCameraStream:
    """Interface for camera streams."""

    def frames(self) -> Generator[FrameBundle, None, None]:  # pragma: no cover - interface
        raise NotImplementedError

    def close(self) -> None:
        return None


class RealSenseStream(BaseCameraStream):
    """RealSense D455 camera reader."""

    def __init__(self, width: int = 640, height: int = 480, fps: int = 30, serial: Optional[str] = None) -> None:
        if rs is None:
            raise RuntimeError("pyrealsense2 not installed; install extras with pip install .[realsense]")

        self._pipeline = rs.pipeline()
        config = rs.config()
        if serial:
            config.enable_device(serial)

        config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        self._align = rs.align(rs.stream.color)
        self._profile = self._pipeline.start(config)
        logger.info("RealSense stream started width=%s height=%s fps=%s serial=%s", width, height, fps, serial or "auto")

    def frames(self) -> Generator[FrameBundle, None, None]:  # pragma: no cover - hardware reliant
        while True:
            frames = self._pipeline.wait_for_frames()
            aligned = self._align.process(frames)
            color_frame = aligned.get_color_frame()
            depth_frame = aligned.get_depth_frame()
            if not color_frame or not depth_frame:
                logger.debug("Skipping incomplete frame")
                continue
            color = np.asanyarray(color_frame.get_data())
            depth = np.asanyarray(depth_frame.get_data())
            yield FrameBundle(color=color, depth=depth, timestamp=color_frame.get_timestamp())

    def close(self) -> None:  # pragma: no cover - hardware reliant
        self._pipeline.stop()
        logger.info("RealSense stream stopped")


class MockCameraStream(BaseCameraStream):
    """Synthetic camera stream for development and tests."""

    def __init__(self, width: int = 640, height: int = 480) -> None:
        self.width = width
        self.height = height
        self._running = True

    def frames(self) -> Generator[FrameBundle, None, None]:
        timestamp = 0.0
        rng = np.random.default_rng(42)
        while self._running:
            color = rng.integers(0, 255, size=(self.height, self.width, 3), dtype=np.uint8)
            depth = rng.integers(0, 2048, size=(self.height, self.width), dtype=np.uint16)
            yield FrameBundle(color=color, depth=depth, timestamp=timestamp)
            timestamp += 1.0 / 30

    def close(self) -> None:
        self._running = False


def build_camera(use_mock: bool, width: int, height: int, fps: int, serial: Optional[str]) -> BaseCameraStream:
    """Factory for camera stream instances."""

    if use_mock:
        logger.warning("Using mock camera stream; no hardware interaction will occur")
        return MockCameraStream(width=width, height=height)
    return RealSenseStream(width=width, height=height, fps=fps, serial=serial)
