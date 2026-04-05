"""
Re-Identification Feature Extractor — appearance-based embeddings for players.

DeepSORT-style Re-ID: extract a feature vector (embedding) from each player
crop, then use cosine similarity to match identities across frames.

This helps recover correct IDs after occlusion when two players look different
(e.g., different jersey colors), whereas ByteTrack alone uses only spatial
proximity (IoU) which can fail when players cross paths.

Requires: pip install deep-sort-realtime
"""

from __future__ import annotations

import logging
import numpy as np

from sports_tracker.detection.detector import DetectionResult
from sports_tracker.tracking.tracker import TrackResult
from sports_tracker.utils.config import ReIDConfig

logger = logging.getLogger(__name__)


class ReIDFeatureExtractor:
    """
    Appearance-based Re-Identification using DeepSORT.

    Replaces the standard ByteTrack tracker with DeepSORT when enabled,
    adding appearance features to the association cost matrix.

    Usage:
        reid = ReIDFeatureExtractor(config)
        tracks = reid.track(frame, detections, frame_index)
    """

    def __init__(self, config: ReIDConfig):
        self.config = config
        self._tracker = None

        if not config.enabled:
            logger.info("Re-ID is disabled.")
            return

        try:
            from deep_sort_realtime.deepsort_tracker import DeepSort

            self._tracker = DeepSort(
                max_age=60,
                n_init=3,
                max_cosine_distance=config.max_cosine_distance,
                nn_budget=config.nn_budget,
                embedder=config.embedder,
                embedder_gpu=True,
            )
            logger.info(
                f"DeepSORT Re-ID initialized: embedder={config.embedder}, "
                f"max_cosine_distance={config.max_cosine_distance}"
            )
        except ImportError:
            logger.warning(
                "deep-sort-realtime not installed. "
                "Install with: pip install deep-sort-realtime"
            )
            self.config.enabled = False

    @property
    def is_enabled(self) -> bool:
        return self.config.enabled and self._tracker is not None

    def track(
        self,
        frame: np.ndarray,
        detections: DetectionResult,
        frame_index: int,
    ) -> TrackResult:
        """
        Run DeepSORT tracking on a frame with detections.

        DeepSORT pipeline:
          1. Extract appearance embedding (CNN) from each player crop
          2. Cascade matching: match by appearance similarity first
          3. IoU matching: match remaining by spatial overlap
          4. Kalman filter: predict and update track states

        Args:
            frame:       BGR image (needed to extract appearance crops).
            detections:  Raw detections from the player detector.
            frame_index: Current frame number.

        Returns:
            TrackResult with Re-ID enhanced persistent IDs.
        """
        if not self.is_enabled:
            raise RuntimeError("Re-ID tracker is not initialized.")

        # Format detections for DeepSORT: list of ([x, y, w, h], conf, class)
        dets = []
        for box, conf, cls in zip(
            detections.boxes,
            detections.confidences,
            detections.class_ids,
        ):
            x1, y1, x2, y2 = box
            dets.append(([x1, y1, x2 - x1, y2 - y1], float(conf), int(cls)))

        # Update DeepSORT — internally:
        #   1. Extracts CNN embeddings from player crops
        #   2. Runs cascade matching (appearance + Kalman)
        #   3. Runs IoU fallback matching
        #   4. Creates/deletes tracks
        tracks = self._tracker.update_tracks(dets, frame=frame)

        # Collect confirmed tracks
        boxes = []
        confs = []
        track_ids = []

        for track in tracks:
            if not track.is_confirmed():
                continue

            ltrb = track.to_ltrb()  # [left, top, right, bottom]
            boxes.append(ltrb)
            confs.append(track.get_det_conf() or 0.0)
            # DeepSORT track_id can be string or int; normalize to int
            tid = track.track_id
            if isinstance(tid, str):
                tid = hash(tid) % (2**31)
            track_ids.append(int(tid))

        return TrackResult(
            boxes=np.array(boxes) if boxes else np.empty((0, 4)),
            confidences=np.array(confs) if confs else np.empty(0),
            class_ids=np.zeros(len(boxes), dtype=int),
            track_ids=np.array(track_ids, dtype=int) if track_ids else np.array([], dtype=int),
            frame_index=frame_index,
        )
