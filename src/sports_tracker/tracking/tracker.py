"""
Multi-Object Tracking Module — ByteTrack & BoT-SORT integration.

Two tracking backends are supported:
  1. Ultralytics built-in (model.track()) — simplest, tightly coupled with YOLO
  2. Supervision sv.ByteTrack — more flexible, decoupled from detector

This module uses the supervision backend for better control and cleaner API.

Pipeline:
  Detection (boxes + confs) → Tracker → Tracks (boxes + confs + persistent IDs)

ByteTrack Algorithm:
  1. Split detections into HIGH and LOW confidence groups
  2. Kalman predict all existing tracks
  3. First association: match HIGH-conf detections to tracks (IoU + Hungarian)
  4. Second association: match LOW-conf detections to unmatched tracks
  5. Create new tracks from remaining high-conf detections
  6. Delete tracks lost for more than track_buffer frames
"""

from __future__ import annotations

import logging
import numpy as np
from dataclasses import dataclass, field

import supervision as sv
from ultralytics import YOLO

from sports_tracker.detection.detector import DetectionResult
from sports_tracker.utils.config import TrackerConfig
from sports_tracker.utils.io import VideoInfo

logger = logging.getLogger(__name__)


@dataclass
class TrackResult:
    """Container for per-frame tracking output."""
    boxes: np.ndarray         # (N, 4) — [x1, y1, x2, y2]
    confidences: np.ndarray    # (N,)
    class_ids: np.ndarray      # (N,)
    track_ids: np.ndarray      # (N,) — persistent integer IDs
    frame_index: int

    @property
    def count(self) -> int:
        return len(self.boxes)

    def to_mot_format(self) -> list[str]:
        """
        Convert to MOTChallenge format lines.
        Format: <frame>, <id>, <x>, <y>, <w>, <h>, <conf>, -1, -1, -1
        """
        lines = []
        for box, conf, tid in zip(self.boxes, self.confidences, self.track_ids):
            x1, y1, x2, y2 = box
            w, h = x2 - x1, y2 - y1
            # MOTChallenge uses 1-indexed frames
            lines.append(
                f"{self.frame_index + 1},{tid},{x1:.2f},{y1:.2f},"
                f"{w:.2f},{h:.2f},{conf:.4f},-1,-1,-1"
            )
        return lines


@dataclass
class TrackStatistics:
    """Accumulated statistics across all frames."""
    total_detections: int = 0
    total_tracks: int = 0
    frames_processed: int = 0
    track_id_set: set = field(default_factory=set)

    @property
    def unique_tracks(self) -> int:
        return len(self.track_id_set)

    def update(self, result: TrackResult) -> None:
        self.total_detections += result.count
        self.total_tracks += result.count
        self.frames_processed += 1
        if result.track_ids is not None:
            self.track_id_set.update(result.track_ids.tolist())


class MultiObjectTracker:
    """
    Multi-object tracker using supervision's ByteTrack implementation.

    Supports both ByteTrack and BoT-SORT-like behavior through configuration.
    The tracker maintains internal state (Kalman filters, track histories)
    and must be called sequentially for each frame.

    Usage:
        tracker = MultiObjectTracker(config, video_info)
        for frame_idx, frame in frames:
            detections = detector.detect(frame, frame_idx)
            tracks = tracker.update(detections)
    """

    def __init__(self, config: TrackerConfig, video_info: VideoInfo):
        self.config = config
        self.video_info = video_info
        self.stats = TrackStatistics()

        # Compute track buffer relative to FPS
        buffer_frames = config.track_buffer
        buffer_seconds = buffer_frames / max(video_info.fps, 1)

        self.tracker = sv.ByteTrack(
            track_activation_threshold=config.track_high_thresh,
            lost_track_buffer=buffer_frames,
            minimum_matching_threshold=config.match_thresh,
            frame_rate=int(video_info.fps),
        )

        logger.info(
            f"Tracker initialized: algorithm={config.algorithm}, "
            f"buffer={buffer_frames} frames ({buffer_seconds:.1f}s), "
            f"high_thresh={config.track_high_thresh}, "
            f"match_thresh={config.match_thresh}"
        )

    def update(self, detections: DetectionResult) -> TrackResult:
        """
        Process detections for a single frame and return tracked results.

        This is the core tracking step:
          1. Convert DetectionResult → sv.Detections
          2. Run ByteTrack association (Kalman predict → IoU match → update)
          3. Extract persistent track IDs
          4. Return TrackResult

        Args:
            detections: Raw detections from the detector for this frame.

        Returns:
            TrackResult with persistent track IDs assigned.
        """
        # Build supervision Detections object
        sv_detections = sv.Detections(
            xyxy=detections.boxes,
            confidence=detections.confidences,
            class_id=detections.class_ids,
        )

        # Run ByteTrack — this performs:
        #   - Kalman filter prediction for all active tracks
        #   - Two-stage IoU association (high-conf then low-conf)
        #   - Track creation / deletion
        tracked = self.tracker.update_with_detections(sv_detections)

        # Extract results
        track_ids = (
            tracked.tracker_id
            if tracked.tracker_id is not None
            else np.array([], dtype=int)
        )

        result = TrackResult(
            boxes=tracked.xyxy,
            confidences=tracked.confidence if tracked.confidence is not None else np.array([]),
            class_ids=tracked.class_id if tracked.class_id is not None else np.array([], dtype=int),
            track_ids=track_ids,
            frame_index=detections.frame_index,
        )

        self.stats.update(result)
        return result

    def reset(self) -> None:
        """Reset tracker state (for new video or segment)."""
        self.tracker.reset()
        self.stats = TrackStatistics()
        logger.info("Tracker state reset.")

    def get_stats(self) -> TrackStatistics:
        return self.stats


class UltralyticsTracker:
    """
    Alternative tracker using Ultralytics built-in model.track().

    This tightly couples detection and tracking in a single call.
    Simpler to use but less flexible than the supervision-based tracker.

    Usage:
        tracker = UltralyticsTracker(det_config, trk_config)
        for result in tracker.track_video("match.mp4"):
            print(result.track_ids)
    """

    def __init__(self, det_config, trk_config: TrackerConfig):
        self.det_config = det_config
        self.trk_config = trk_config
        self.model = YOLO(det_config.model)

        # Select tracker config file
        if trk_config.config_path:
            self.tracker_yaml = trk_config.config_path
        elif trk_config.algorithm == "botsort":
            self.tracker_yaml = "botsort.yaml"
        else:
            self.tracker_yaml = "bytetrack.yaml"

        logger.info(
            f"Ultralytics tracker: {self.tracker_yaml}"
        )

    def track_video(self, video_path: str):
        """
        Run detection + tracking on a full video.

        Yields TrackResult for each frame.
        """
        results = self.model.track(
            source=video_path,
            tracker=self.tracker_yaml,
            persist=True,
            conf=self.det_config.confidence,
            iou=self.det_config.iou_nms,
            classes=self.det_config.classes,
            imgsz=self.det_config.imgsz,
            half=self.det_config.half,
            stream=True,
            verbose=False,
        )

        for frame_idx, r in enumerate(results):
            boxes = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            cls_ids = r.boxes.cls.cpu().numpy().astype(int)
            track_ids = (
                r.boxes.id.cpu().numpy().astype(int)
                if r.boxes.id is not None
                else np.array([], dtype=int)
            )

            yield TrackResult(
                boxes=boxes,
                confidences=confs,
                class_ids=cls_ids,
                track_ids=track_ids,
                frame_index=frame_idx,
            )
