"""
Object Detection Module — YOLOv8 wrapper for player detection.

Handles model loading, inference, device selection, and result formatting.
The detector outputs raw detections (bounding boxes + confidence scores)
that are then fed into the tracking module.
"""

from __future__ import annotations

import logging
import numpy as np
import torch
from dataclasses import dataclass
from pathlib import Path

from ultralytics import YOLO

from sports_tracker.utils.config import DetectorConfig

logger = logging.getLogger(__name__)


@dataclass
class DetectionResult:
    """Container for per-frame detection output."""
    boxes: np.ndarray       # (N, 4) — [x1, y1, x2, y2] in pixel coords
    confidences: np.ndarray  # (N,)   — detection confidence scores
    class_ids: np.ndarray    # (N,)   — COCO class IDs
    frame_index: int         # which frame these detections belong to

    @property
    def count(self) -> int:
        return len(self.boxes)

    def filter_by_confidence(self, min_conf: float) -> DetectionResult:
        """Return a new result with only detections above min_conf."""
        mask = self.confidences >= min_conf
        return DetectionResult(
            boxes=self.boxes[mask],
            confidences=self.confidences[mask],
            class_ids=self.class_ids[mask],
            frame_index=self.frame_index,
        )


class PlayerDetector:
    """
    YOLOv8-based player detector.

    Usage:
        detector = PlayerDetector(config)
        result = detector.detect(frame, frame_index=0)
    """

    def __init__(self, config: DetectorConfig):
        self.config = config
        self.device = self._resolve_device(config.device)
        self.model = self._load_model(config.model)

        logger.info(
            f"Detector initialized: model={config.model}, "
            f"device={self.device}, imgsz={config.imgsz}, "
            f"half={config.half}"
        )

    def _resolve_device(self, device: str) -> str:
        """Auto-detect the best available device."""
        if device != "auto":
            return device
        if torch.cuda.is_available():
            return "0"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def _load_model(self, model_path: str) -> YOLO:
        """Load YOLOv8 model (auto-downloads if not present)."""
        model = YOLO(model_path)
        logger.info(f"Loaded YOLO model: {model_path}")
        return model

    def detect(self, frame: np.ndarray, frame_index: int = 0) -> DetectionResult:
        """
        Run detection on a single frame.

        Args:
            frame:       BGR image as numpy array (H, W, 3).
            frame_index: Frame number for reference.

        Returns:
            DetectionResult with bounding boxes, confidences, and class IDs.
        """
        results = self.model(
            frame,
            conf=self.config.confidence,
            iou=self.config.iou_nms,
            classes=self.config.classes,
            imgsz=self.config.imgsz,
            half=self.config.half,
            device=self.device,
            verbose=False,
        )[0]

        boxes = results.boxes.xyxy.cpu().numpy()
        confidences = results.boxes.conf.cpu().numpy()
        class_ids = results.boxes.cls.cpu().numpy().astype(int)

        return DetectionResult(
            boxes=boxes,
            confidences=confidences,
            class_ids=class_ids,
            frame_index=frame_index,
        )

    def warmup(self) -> None:
        """Run a dummy inference to warm up the model (JIT compilation, etc.)."""
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        self.detect(dummy, frame_index=-1)
        logger.info("Detector warmup complete.")
