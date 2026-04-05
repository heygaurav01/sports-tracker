"""
Visualization & Annotation Module — draw tracking results on frames.

Provides a clean, configurable annotation pipeline using the supervision
library. Supports:
  - Bounding boxes with track IDs
  - Motion trails (trace lines showing recent trajectory)
  - Team-colored boxes
  - Confidence score labels
  - Track statistics overlay
"""

from __future__ import annotations

import logging
import cv2
import numpy as np

import supervision as sv

from sports_tracker.tracking.tracker import TrackResult
from sports_tracker.utils.config import VisualizationConfig
from sports_tracker.utils.io import VideoInfo

logger = logging.getLogger(__name__)

# Color palette for track IDs (BGR)
TRACK_COLORS = [
    (230, 159, 0),    # orange
    (86, 180, 233),   # sky blue
    (0, 158, 115),    # green
    (240, 228, 66),   # yellow
    (0, 114, 178),    # blue
    (213, 94, 0),     # vermilion
    (204, 121, 167),  # pink
    (0, 0, 0),        # black
]


def get_track_color(track_id: int) -> tuple[int, int, int]:
    """Get a consistent color for a given track ID."""
    return TRACK_COLORS[track_id % len(TRACK_COLORS)]


class TrackAnnotator:
    """
    Annotate frames with tracking results.

    Uses supervision library annotators for clean, anti-aliased rendering.

    Usage:
        annotator = TrackAnnotator(vis_config, video_info)
        annotated_frame = annotator.annotate(frame, track_result)
    """

    def __init__(self, config: VisualizationConfig, video_info: VideoInfo):
        self.config = config
        self.video_info = video_info

        # Compute trace length in frames from seconds
        trace_frames = int(config.trace_length_sec * video_info.fps)

        # Initialize supervision annotators
        self.box_annotator = sv.BoxAnnotator(
            thickness=config.box_thickness,
        )
        self.label_annotator = sv.LabelAnnotator(
            text_scale=config.text_scale,
            text_padding=5,
            text_thickness=1,
        )
        self.trace_annotator = sv.TraceAnnotator(
            trace_length=trace_frames,
            thickness=max(1, config.box_thickness - 1),
        )

        logger.info(
            f"Annotator initialized: trace_length={trace_frames} frames, "
            f"box_thickness={config.box_thickness}"
        )

    def annotate(
        self,
        frame: np.ndarray,
        tracks: TrackResult,
        team_labels: np.ndarray | None = None,
        team_colors: list[tuple[int, int, int]] | None = None,
    ) -> np.ndarray:
        """
        Draw tracking results on a frame.

        Args:
            frame:        BGR image to annotate (will be copied).
            tracks:       Tracking results for this frame.
            team_labels:  Optional (N,) team assignments per player.
            team_colors:  Optional BGR colors per team.

        Returns:
            Annotated BGR frame.
        """
        annotated = frame.copy()

        if tracks.count == 0:
            return annotated

        # Build supervision Detections for the annotators
        sv_detections = sv.Detections(
            xyxy=tracks.boxes,
            confidence=tracks.confidences,
            class_id=tracks.class_ids,
            tracker_id=tracks.track_ids,
        )

        # Build labels
        labels = self._build_labels(tracks, team_labels)

        # Draw traces (motion trails) first — they go behind boxes
        if self.config.draw_traces:
            annotated = self.trace_annotator.annotate(annotated, sv_detections)

        # Draw bounding boxes
        if self.config.draw_boxes:
            annotated = self.box_annotator.annotate(annotated, sv_detections)

        # Draw labels
        if self.config.draw_labels:
            annotated = self.label_annotator.annotate(
                annotated, sv_detections, labels=labels
            )

        return annotated

    def _build_labels(
        self,
        tracks: TrackResult,
        team_labels: np.ndarray | None,
    ) -> list[str]:
        """Build label strings for each tracked player."""
        labels = []
        for i in range(tracks.count):
            parts = [f"#{tracks.track_ids[i]}"]

            if self.config.show_confidence:
                parts.append(f"{tracks.confidences[i]:.2f}")

            if self.config.show_team_color and team_labels is not None:
                team = team_labels[i]
                if team >= 0:
                    parts.append(f"T{team}")

            labels.append(" ".join(parts))

        return labels

    def draw_stats_overlay(
        self,
        frame: np.ndarray,
        frame_index: int,
        active_tracks: int,
        total_unique: int,
        fps: float = 0.0,
    ) -> np.ndarray:
        """
        Draw a statistics overlay in the top-left corner.

        Shows: frame number, active tracks, total unique IDs, processing FPS.
        """
        lines = [
            f"Frame: {frame_index}",
            f"Active: {active_tracks}",
            f"Unique IDs: {total_unique}",
        ]
        if fps > 0:
            lines.append(f"FPS: {fps:.1f}")

        y_offset = 30
        for line in lines:
            cv2.putText(
                frame, line,
                (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 255, 0), 2,
            )
            y_offset += 25

        return frame
