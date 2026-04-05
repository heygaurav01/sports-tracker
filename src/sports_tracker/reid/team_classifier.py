"""
Team Classification Module — assign players to teams by jersey color.

Approach:
  1. Crop each detected player from the frame
  2. Extract the torso region (middle 50% of bounding box) to avoid
     background, legs, and head
  3. Convert to HSV color space and compute mean color
  4. Cluster all player colors using K-Means (K = n_teams + referees)
  5. Assign each player a team label (0, 1, 2, ...)
"""

from __future__ import annotations

import logging
import numpy as np
import cv2

from sports_tracker.utils.config import TeamClassificationConfig

logger = logging.getLogger(__name__)


class TeamClassifier:
    """
    Classify players into teams based on jersey color.

    The classifier fits K-Means on the first N frames to learn team colors,
    then predicts team assignments for subsequent frames.

    Usage:
        classifier = TeamClassifier(config)
        labels = classifier.classify(frame, boxes)
        # labels: [0, 0, 1, 1, 2, 0, ...]  (team_id per player)
    """

    def __init__(self, config: TeamClassificationConfig):
        self.config = config
        self._kmeans: KMeans | None = None
        self._fitted = False
        self._color_buffer: list[np.ndarray] = []
        self._warmup_frames = 30  # Collect samples before fitting

        if not config.enabled:
            logger.info("Team classification is disabled.")
            return

        logger.info(
            f"Team classifier initialized: method={config.method}, "
            f"n_clusters={config.n_clusters}"
        )

    @property
    def is_enabled(self) -> bool:
        return self.config.enabled

    def _extract_jersey_color(
        self,
        frame: np.ndarray,
        box: np.ndarray,
    ) -> np.ndarray:
        """
        Extract dominant color from the torso region of a player crop.

        Args:
            frame: Full BGR frame.
            box:   [x1, y1, x2, y2] bounding box.

        Returns:
            Mean color as a 3-element array (HSV or RGB depending on method).
        """
        x1, y1, x2, y2 = box.astype(int)

        # Clamp to frame boundaries
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return np.zeros(3)

        # Extract torso region (center 50%)
        ch, cw = crop.shape[:2]
        torso = crop[ch // 4 : 3 * ch // 4, cw // 4 : 3 * cw // 4]
        if torso.size == 0:
            torso = crop

        if self.config.method == "kmeans_hsv":
            torso = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)

        # Mean color of the torso
        return torso.reshape(-1, 3).mean(axis=0)

    def classify(
        self,
        frame: np.ndarray,
        boxes: np.ndarray,
    ) -> np.ndarray:
        """
        Classify players into teams based on jersey color.

        Args:
            frame: BGR image.
            boxes: (N, 4) array of [x1, y1, x2, y2] bounding boxes.

        Returns:
            (N,) array of integer team labels.
        """
        if not self.is_enabled or len(boxes) == 0:
            return np.full(len(boxes), -1, dtype=int)

        # Extract colors for all players
        colors = np.array([
            self._extract_jersey_color(frame, box) for box in boxes
        ])

        # Warmup phase: accumulate color samples before fitting
        if not self._fitted:
            self._color_buffer.append(colors)
            total_samples = sum(len(c) for c in self._color_buffer)

            if total_samples >= self._warmup_frames * 2:
                from sklearn.cluster import KMeans

                all_colors = np.vstack(self._color_buffer)
                self._kmeans = KMeans(
                    n_clusters=self.config.n_clusters,
                    random_state=42,
                    n_init=10,
                )
                self._kmeans.fit(all_colors)
                self._fitted = True
                logger.info(
                    f"Team classifier fitted on {len(all_colors)} samples. "
                    f"Cluster centers: {self._kmeans.cluster_centers_}"
                )

        # Predict team labels
        if self._fitted and len(colors) > 0:
            return self._kmeans.predict(colors)

        return np.full(len(boxes), -1, dtype=int)

    def get_team_colors_bgr(self) -> list[tuple[int, int, int]]:
        """
        Get representative BGR colors for each team (for visualization).
        """
        if not self._fitted:
            return [(255, 255, 255)] * self.config.n_clusters

        colors = []
        for center in self._kmeans.cluster_centers_:
            if self.config.method == "kmeans_hsv":
                hsv = center.astype(np.uint8).reshape(1, 1, 3)
                bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR).flatten()
                colors.append(tuple(int(c) for c in bgr))
            else:
                colors.append(tuple(int(c) for c in center))

        return colors
