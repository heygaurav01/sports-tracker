"""Tests for video I/O utilities."""

import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from sports_tracker.utils.io import VideoInfo, VideoWriter, frame_generator


def _create_test_video(path: str, n_frames: int = 30, fps: float = 30.0):
    """Create a small test video."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, fps, (320, 240))
    for i in range(n_frames):
        frame = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
        writer.write(frame)
    writer.release()


def test_video_info():
    """Test VideoInfo extraction from a test video."""
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        path = f.name

    _create_test_video(path, n_frames=30, fps=30.0)
    info = VideoInfo.from_video_path(path)

    assert info.width == 320
    assert info.height == 240
    assert abs(info.fps - 30.0) < 1.0
    assert info.total_frames == 30
    assert info.resolution == (320, 240)

    Path(path).unlink()


def test_frame_generator():
    """Test frame generator yields correct frames."""
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        path = f.name

    _create_test_video(path, n_frames=30)

    frames = list(frame_generator(path, start_frame=0, end_frame=10))
    assert len(frames) == 10
    assert frames[0][0] == 0   # first frame index
    assert frames[0][1].shape == (240, 320, 3)  # frame shape

    Path(path).unlink()


def test_video_writer():
    """Test VideoWriter creates a valid output video."""
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        input_path = f.name
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        output_path = f.name

    _create_test_video(input_path, n_frames=10)
    info = VideoInfo.from_video_path(input_path)

    with VideoWriter(output_path, info) as writer:
        for _, frame in frame_generator(input_path):
            writer.write_frame(frame)

    output_info = VideoInfo.from_video_path(output_path)
    assert output_info.total_frames == 10
    assert output_info.width == 320
    assert output_info.height == 240

    Path(input_path).unlink()
    Path(output_path).unlink()


if __name__ == "__main__":
    test_video_info()
    test_frame_generator()
    test_video_writer()
    print("All I/O tests passed!")
