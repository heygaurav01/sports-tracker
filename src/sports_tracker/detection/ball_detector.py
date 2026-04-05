"""
Ball Detection Module — SAHI-based tiled inference for small object detection.

The ball in broadcast footage is often < 10x10 pixels. Standard YOLO at 640px
input misses it. SAHI slices the frame into overlapping tiles, runs detection
on each tile, then merges results with NMS.
"""

from __future__ import annotations

import logging
import numpy as np
from dataclasses import dataclass

from sports_tracker.detection.detector import DetectionResult
from sports_tracker.utils.config import BallDetectionConfig

logger = logging.getLogger(__name__)


class BallDetector:
    """
    Tiled (SAHI) ball detector for small-object detection.

    Requires: pip install sahi

    Usage:
        detector = BallDetector(config, device="auto")
        result = detector.detect(frame, frame_index=0)
    """

    def __init__(self, config: BallDetectionConfig, device: str = "auto"):
        self.config = config

        if not config.enabled:
            logger.info("Ball detection is disabled.")
            return

        # Resolve device
        resolved_device = self._resolve_device(device)

        try:
            from sahi import AutoDetectionModel
            self._sahi_model = AutoDetectionModel.from_pretrained(
                model_type="yolov8",
                model_path=config.model,
                confidence_threshold=config.confidence,
                device=resolved_device,
            )
            logger.info(f"Ball detector initialized: model={config.model}")
        except ImportError:
            logger.warning(
                "SAHI not installed. Install with: pip install sahi"
            )
            self._sahi_model = None
            self.config.enabled = False

    @staticmethod
    def _resolve_device(device: str) -> str:
        """Auto-detect best available device."""
        if device != "auto":
            return device
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda:0"
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps"
        except ImportError:
            pass
        return "cpu"

    def detect(self, frame: np.ndarray, frame_index: int = 0) -> DetectionResult:
        """
        Run tiled inference on a single frame for ball detection.

        Args:
            frame:       BGR image as numpy array (H, W, 3).
            frame_index: Frame number for reference.

        Returns:
            DetectionResult with ball bounding boxes.
        """
        if not self.config.enabled:
            return DetectionResult(
                boxes=np.empty((0, 4)),
                confidences=np.empty(0),
                class_ids=np.empty(0, dtype=int),
                frame_index=frame_index,
            )

        from sahi.predict import get_sliced_prediction

        result = get_sliced_prediction(
            frame,
            self._sahi_model,
            slice_height=self.config.slice_height,
            slice_width=self.config.slice_width,
            overlap_height_ratio=self.config.overlap_ratio,
            overlap_width_ratio=self.config.overlap_ratio,
            verbose=0,
        )

        boxes = []
        confidences = []
        for pred in result.object_prediction_list:
            bbox = pred.bbox
            boxes.append([bbox.minx, bbox.miny, bbox.maxx, bbox.maxy])
            confidences.append(pred.score.value)

        boxes = np.array(boxes) if boxes else np.empty((0, 4))
        confidences = np.array(confidences) if confidences else np.empty(0)
        class_ids = np.full(len(confidences), 32, dtype=int)  # 32 = sports ball

        return DetectionResult(
            boxes=boxes,
            confidences=confidences,
            class_ids=class_ids,
            frame_index=frame_index,
        )
