"""
Video I/O utilities — frame reading, video metadata, output writing.
"""

from __future__ import annotations

import cv2
import numpy as np
from dataclasses import dataclass
from pathlib import Path
from typing import Generator


@dataclass
class VideoInfo:
    """Metadata about a video file."""
    width: int
    height: int
    fps: float
    total_frames: int
    path: str

    @classmethod
    def from_video_path(cls, video_path: str | Path) -> VideoInfo:
        video_path = str(video_path)
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")

        info = cls(
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fps=cap.get(cv2.CAP_PROP_FPS),
            total_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            path=video_path,
        )
        cap.release()
        return info

    @property
    def resolution(self) -> tuple[int, int]:
        return (self.width, self.height)


def frame_generator(
    video_path: str | Path,
    start_frame: int = 0,
    end_frame: int = -1,
    frame_skip: int = 0,
) -> Generator[tuple[int, np.ndarray], None, None]:
    """
    Yield (frame_index, frame) tuples from a video file.

    Args:
        video_path:   Path to the video.
        start_frame:  First frame to read (0-indexed).
        end_frame:    Last frame to read (-1 = until end).
        frame_skip:   Number of frames to skip between reads (0 = none).

    Yields:
        (frame_index, frame) where frame is a BGR numpy array.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if end_frame < 0:
        end_frame = total

    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    frame_idx = start_frame
    while frame_idx < end_frame:
        ret, frame = cap.read()
        if not ret:
            break

        yield frame_idx, frame
        frame_idx += 1

        # Skip frames if requested
        for _ in range(frame_skip):
            ret = cap.grab()
            if not ret:
                break
            frame_idx += 1

    cap.release()


class VideoWriter:
    """Context-managed video writer with proper codec handling."""

    def __init__(
        self,
        output_path: str | Path,
        video_info: VideoInfo,
        codec: str = "mp4v",
    ):
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        fourcc = cv2.VideoWriter_fourcc(*codec)
        self.writer = cv2.VideoWriter(
            str(self.output_path),
            fourcc,
            video_info.fps,
            video_info.resolution,
        )
        if not self.writer.isOpened():
            raise RuntimeError(f"Cannot create video writer: {self.output_path}")

    def write_frame(self, frame: np.ndarray) -> None:
        self.writer.write(frame)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()
        return False

    def release(self) -> None:
        if self.writer is not None:
            self.writer.release()
            self.writer = None
