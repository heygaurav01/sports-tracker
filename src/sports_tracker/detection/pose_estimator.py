"""
Pose Estimation Module — YOLOv8-Pose for player skeleton detection.

Detects 17 COCO keypoints per player in a single forward pass:
  0: Nose          1: Left Eye       2: Right Eye
  3: Left Ear      4: Right Ear      5: Left Shoulder
  6: Right Shoulder 7: Left Elbow    8: Right Elbow
  9: Left Wrist    10: Right Wrist   11: Left Hip
  12: Right Hip    13: Left Knee     14: Right Knee
  15: Left Ankle   16: Right Ankle

Sports applications:
  - Action recognition (running, kicking, jumping, sliding)
  - Improved Re-ID (pose-aligned features resist pose variation)
  - Offside detection (foot keypoints projected onto field plane)
  - Player orientation estimation (facing direction)
  - Injury risk detection (abnormal body configurations)
"""

from __future__ import annotations

import logging
import numpy as np
import cv2

from ultralytics import YOLO

logger = logging.getLogger(__name__)

# COCO keypoint names and skeleton connections
KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

# Skeleton edges for drawing (pairs of keypoint indices)
SKELETON_EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4),           # Head
    (5, 6),                                     # Shoulders
    (5, 7), (7, 9), (6, 8), (8, 10),           # Arms
    (5, 11), (6, 12),                           # Torso
    (11, 12),                                   # Hips
    (11, 13), (13, 15), (12, 14), (14, 16),    # Legs
]

# Colors for left (blue) and right (red) sides
SKELETON_COLORS = {
    "left": (255, 128, 0),    # Blue-orange (BGR)
    "right": (0, 128, 255),   # Orange-red (BGR)
    "center": (0, 255, 0),    # Green
}


class PoseResult:
    """Container for pose estimation output for a single frame."""

    def __init__(
        self,
        boxes: np.ndarray,
        confidences: np.ndarray,
        keypoints: np.ndarray,
        keypoint_confidences: np.ndarray,
        frame_index: int,
    ):
        self.boxes = boxes                           # (N, 4) [x1, y1, x2, y2]
        self.confidences = confidences                # (N,)
        self.keypoints = keypoints                    # (N, 17, 2) pixel coords
        self.keypoint_confidences = keypoint_confidences  # (N, 17)
        self.frame_index = frame_index

    @property
    def count(self) -> int:
        return len(self.boxes)

    def get_player_keypoints(self, idx: int) -> dict[str, tuple[float, float, float]]:
        """
        Get named keypoints for a specific player.

        Returns:
            Dict of keypoint_name → (x, y, confidence).
        """
        result = {}
        for i, name in enumerate(KEYPOINT_NAMES):
            x, y = self.keypoints[idx, i]
            conf = self.keypoint_confidences[idx, i]
            result[name] = (float(x), float(y), float(conf))
        return result

    def get_player_orientation(self, idx: int) -> str:
        """
        Estimate player facing direction from shoulder keypoints.

        Returns: "left", "right", or "unknown".
        """
        kp = self.keypoints[idx]
        kp_conf = self.keypoint_confidences[idx]

        l_shoulder_conf = kp_conf[5]
        r_shoulder_conf = kp_conf[6]

        if l_shoulder_conf < 0.3 or r_shoulder_conf < 0.3:
            return "unknown"

        l_shoulder_x = kp[5, 0]
        r_shoulder_x = kp[6, 0]

        # If left shoulder is to the right of right shoulder in image,
        # player is facing away/left
        if l_shoulder_x > r_shoulder_x:
            return "left"
        return "right"


class PoseEstimator:
    """
    YOLOv8-Pose based player pose estimator.

    Detects player bounding boxes AND 17 skeleton keypoints in a single pass.

    Usage:
        estimator = PoseEstimator(model="yolov8m-pose.pt")
        result = estimator.estimate(frame, frame_index=0)

        # Access keypoints
        for i in range(result.count):
            kps = result.get_player_keypoints(i)
            print(f"Player {i} nose at: {kps['nose']}")
    """

    def __init__(
        self,
        model: str = "yolov8m-pose.pt",
        confidence: float = 0.25,
        device: str = "auto",
    ):
        self.confidence = confidence

        # Resolve device
        import torch
        if device == "auto":
            if torch.cuda.is_available():
                device = "0"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device

        self.model = YOLO(model)
        logger.info(f"Pose estimator initialized: model={model}, device={device}")

    def estimate(self, frame: np.ndarray, frame_index: int = 0) -> PoseResult:
        """
        Run pose estimation on a single frame.

        Args:
            frame:       BGR image as numpy array (H, W, 3).
            frame_index: Frame number for reference.

        Returns:
            PoseResult with bounding boxes and 17 keypoints per player.
        """
        results = self.model(
            frame,
            conf=self.confidence,
            device=self.device,
            verbose=False,
        )[0]

        boxes = results.boxes.xyxy.cpu().numpy()
        confidences = results.boxes.conf.cpu().numpy()

        # Keypoints: (N, 17, 3) where last dim is [x, y, confidence]
        if results.keypoints is not None and results.keypoints.xy is not None:
            keypoints = results.keypoints.xy.cpu().numpy()          # (N, 17, 2)
            keypoint_conf = results.keypoints.conf.cpu().numpy()    # (N, 17)
        else:
            n = len(boxes)
            keypoints = np.zeros((n, 17, 2))
            keypoint_conf = np.zeros((n, 17))

        return PoseResult(
            boxes=boxes,
            confidences=confidences,
            keypoints=keypoints,
            keypoint_confidences=keypoint_conf,
            frame_index=frame_index,
        )

    def draw_poses(
        self,
        frame: np.ndarray,
        pose_result: PoseResult,
        min_keypoint_conf: float = 0.3,
        draw_skeleton: bool = True,
        draw_keypoints: bool = True,
    ) -> np.ndarray:
        """
        Draw pose skeletons on a frame.

        Args:
            frame:             BGR image (will be copied).
            pose_result:       Pose estimation results.
            min_keypoint_conf: Minimum confidence to draw a keypoint.
            draw_skeleton:     Draw skeleton edges connecting keypoints.
            draw_keypoints:    Draw keypoint circles.

        Returns:
            Annotated BGR frame.
        """
        annotated = frame.copy()

        for i in range(pose_result.count):
            kps = pose_result.keypoints[i]        # (17, 2)
            kps_conf = pose_result.keypoint_confidences[i]  # (17,)

            # Draw skeleton edges
            if draw_skeleton:
                for (start_idx, end_idx) in SKELETON_EDGES:
                    if (kps_conf[start_idx] < min_keypoint_conf or
                            kps_conf[end_idx] < min_keypoint_conf):
                        continue

                    start_pt = tuple(kps[start_idx].astype(int))
                    end_pt = tuple(kps[end_idx].astype(int))

                    # Color by side
                    name_start = KEYPOINT_NAMES[start_idx]
                    if "left" in name_start:
                        color = SKELETON_COLORS["left"]
                    elif "right" in name_start:
                        color = SKELETON_COLORS["right"]
                    else:
                        color = SKELETON_COLORS["center"]

                    cv2.line(annotated, start_pt, end_pt, color, 2, cv2.LINE_AA)

            # Draw keypoint circles
            if draw_keypoints:
                for j in range(17):
                    if kps_conf[j] < min_keypoint_conf:
                        continue
                    pt = tuple(kps[j].astype(int))
                    cv2.circle(annotated, pt, 3, (0, 255, 255), -1, cv2.LINE_AA)

        return annotated
