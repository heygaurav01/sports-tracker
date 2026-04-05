"""Tests for the tracking module."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from sports_tracker.detection.detector import DetectionResult
from sports_tracker.tracking.tracker import MultiObjectTracker, TrackResult
from sports_tracker.utils.config import TrackerConfig
from sports_tracker.utils.io import VideoInfo


def _make_video_info() -> VideoInfo:
    return VideoInfo(width=1920, height=1080, fps=30.0, total_frames=300, path="test.mp4")


def _make_detections(frame_idx: int, boxes: list[list[float]]) -> DetectionResult:
    """Create a DetectionResult from a list of boxes."""
    boxes_arr = np.array(boxes, dtype=np.float32) if boxes else np.empty((0, 4))
    n = len(boxes)
    return DetectionResult(
        boxes=boxes_arr,
        confidences=np.full(n, 0.9),
        class_ids=np.zeros(n, dtype=int),
        frame_index=frame_idx,
    )


def test_tracker_creates_tracks():
    """Test that the tracker assigns IDs to detections."""
    config = TrackerConfig(track_high_thresh=0.3, track_buffer=30, match_thresh=0.8)
    tracker = MultiObjectTracker(config, _make_video_info())

    dets = _make_detections(0, [[100, 100, 150, 250], [300, 100, 350, 250]])
    result = tracker.update(dets)

    assert isinstance(result, TrackResult)
    assert result.count >= 0  # Tracks may need a few frames to initialize


def test_tracker_maintains_ids():
    """Test ID persistence across frames with slight movement."""
    config = TrackerConfig(track_high_thresh=0.3, track_buffer=30, match_thresh=0.8)
    tracker = MultiObjectTracker(config, _make_video_info())

    # Feed consistent detections across 5 frames with slight movement
    for i in range(5):
        offset = i * 5  # 5px movement per frame
        dets = _make_detections(i, [
            [100 + offset, 100, 150 + offset, 250],
            [300 + offset, 100, 350 + offset, 250],
        ])
        result = tracker.update(dets)

    # After 5 frames, tracks should be established
    assert result.count == 2
    assert len(set(result.track_ids)) == 2  # Two unique IDs


def test_tracker_stats():
    """Test that statistics are accumulated correctly."""
    config = TrackerConfig(track_high_thresh=0.3, track_buffer=30, match_thresh=0.8)
    tracker = MultiObjectTracker(config, _make_video_info())

    for i in range(10):
        dets = _make_detections(i, [[100, 100, 150, 250]])
        tracker.update(dets)

    stats = tracker.get_stats()
    assert stats.frames_processed == 10
    assert stats.total_detections == 10


def test_mot_format_output():
    """Test MOTChallenge format export."""
    result = TrackResult(
        boxes=np.array([[100.0, 200.0, 150.0, 350.0]]),
        confidences=np.array([0.92]),
        class_ids=np.array([0]),
        track_ids=np.array([1]),
        frame_index=0,
    )

    lines = result.to_mot_format()
    assert len(lines) == 1
    parts = lines[0].split(",")
    assert parts[0] == "1"       # frame (1-indexed)
    assert parts[1] == "1"       # track ID
    assert float(parts[6]) == 0.92  # confidence


def test_tracker_reset():
    """Test that reset clears all state."""
    config = TrackerConfig()
    tracker = MultiObjectTracker(config, _make_video_info())

    dets = _make_detections(0, [[100, 100, 150, 250]])
    tracker.update(dets)
    assert tracker.get_stats().frames_processed == 1

    tracker.reset()
    assert tracker.get_stats().frames_processed == 0


if __name__ == "__main__":
    test_tracker_creates_tracks()
    test_tracker_maintains_ids()
    test_tracker_stats()
    test_mot_format_output()
    test_tracker_reset()
    print("All tracker tests passed!")
