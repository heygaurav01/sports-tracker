"""
Main Pipeline Orchestrator — end-to-end video processing.

This is the central module that connects all components:

  Input Video
      ↓
  Frame Extraction (utils/io.py)
      ↓
  Object Detection (detection/detector.py)
      ↓  optionally: Ball Detection (detection/ball_detector.py)
      ↓  optionally: Pose Estimation (detection/pose_estimator.py)
      ↓
  Multi-Object Tracking (tracking/tracker.py)
      ↓  optionally: Re-ID (reid/feature_extractor.py)
      ↓  optionally: Team Classification (reid/team_classifier.py)
      ↓
  Visualization (visualization/annotator.py)
      ↓
  Output: Annotated Video + MOTChallenge Tracks

Usage:
    from sports_tracker.pipeline import TrackingPipeline
    from sports_tracker.utils.config import load_config

    config = load_config("configs/pipeline.yaml")
    pipeline = TrackingPipeline(config)
    pipeline.run()
"""

from __future__ import annotations

import logging
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from sports_tracker.detection.detector import PlayerDetector
from sports_tracker.detection.ball_detector import BallDetector
from sports_tracker.detection.pose_estimator import PoseEstimator
from sports_tracker.tracking.tracker import MultiObjectTracker
from sports_tracker.reid.feature_extractor import ReIDFeatureExtractor
from sports_tracker.reid.team_classifier import TeamClassifier
from sports_tracker.visualization.annotator import TrackAnnotator
from sports_tracker.utils.config import PipelineConfig
from sports_tracker.utils.io import VideoInfo, VideoWriter, frame_generator

logger = logging.getLogger(__name__)


class TrackingPipeline:
    """
    End-to-end multi-object tracking pipeline.

    Orchestrates:
      1. Video I/O
      2. Player detection (YOLOv8)
      3. Multi-object tracking (ByteTrack / BoT-SORT)
      4. Optional: Re-ID (DeepSORT)
      5. Optional: Team classification (jersey colors)
      6. Optional: Ball detection (SAHI)
      7. Optional: Pose estimation (YOLOv8-pose)
      8. Visualization and output
    """

    def __init__(self, config: PipelineConfig):
        self.config = config

        # Create output directory with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        video_name = Path(config.input.video_path).stem
        self.run_dir = Path(config.output.output_dir) / f"{timestamp}_{video_name}"
        self.run_dir.mkdir(parents=True, exist_ok=True)

        # Load video metadata
        self.video_info = VideoInfo.from_video_path(config.input.video_path)
        logger.info(
            f"Video loaded: {self.video_info.width}x{self.video_info.height} "
            f"@ {self.video_info.fps:.1f} FPS, "
            f"{self.video_info.total_frames} frames"
        )

        # Initialize components
        self.detector = PlayerDetector(config.detector)
        self.tracker = MultiObjectTracker(config.tracker, self.video_info)
        self.annotator = TrackAnnotator(config.visualization, self.video_info)

        # Optional components
        self.reid = ReIDFeatureExtractor(config.reid)
        self.team_classifier = TeamClassifier(config.team_classification)
        self.ball_detector = BallDetector(config.ball_detection, device=config.detector.device)

        # Pose estimator (optional)
        self.pose_estimator = None
        if config.pose_estimation.enabled:
            self.pose_estimator = PoseEstimator(
                model=config.pose_estimation.model,
                confidence=config.pose_estimation.confidence,
                device=config.detector.device,
            )

        # Track output storage
        self._mot_lines: list[str] = []

    def run(self) -> Path:
        """
        Execute the full tracking pipeline.

        Returns:
            Path to the output directory containing results.
        """
        logger.info("=" * 60)
        logger.info("STARTING TRACKING PIPELINE")
        logger.info("=" * 60)

        # Warmup detector
        self.detector.warmup()

        # Setup output video writer
        output_video_path = self.run_dir / "tracked_output.mp4"
        writer = None
        if self.config.output.save_video:
            writer = VideoWriter(
                output_video_path,
                self.video_info,
                codec=self.config.output.video_codec,
            )

        # Processing loop
        start_time = time.time()
        frame_count = 0
        fps_counter = 0
        fps_timer = time.time()
        current_fps = 0.0

        try:
            frames = frame_generator(
                self.config.input.video_path,
                start_frame=self.config.input.start_frame,
                end_frame=self.config.input.end_frame,
                frame_skip=self.config.input.frame_skip,
            )

            for frame_idx, frame in frames:
                # ── Step 1: Detect players ──────────────────────
                detections = self.detector.detect(frame, frame_idx)

                # ── Step 2: Track objects ───────────────────────
                if self.reid.is_enabled:
                    # Use DeepSORT Re-ID tracker instead of ByteTrack
                    tracks = self.reid.track(frame, detections, frame_idx)
                    # Update stats manually since ByteTrack is bypassed
                    self.tracker.stats.update(tracks)
                else:
                    # Standard ByteTrack / BoT-SORT tracking
                    tracks = self.tracker.update(detections)

                # ── Step 3: Team classification (optional) ──────
                team_labels = None
                team_colors = None
                if self.team_classifier.is_enabled and tracks.count > 0:
                    team_labels = self.team_classifier.classify(
                        frame, tracks.boxes
                    )
                    team_colors = self.team_classifier.get_team_colors_bgr()

                # ── Step 4: Ball detection (optional) ───────────
                ball_result = None
                if self.config.ball_detection.enabled:
                    ball_result = self.ball_detector.detect(frame, frame_idx)

                # ── Step 5: Pose estimation (optional) ─────────
                pose_result = None
                if self.pose_estimator is not None:
                    pose_result = self.pose_estimator.estimate(frame, frame_idx)

                # ── Step 6: Annotate frame ──────────────────────
                annotated = self.annotator.annotate(
                    frame, tracks, team_labels, team_colors
                )

                # Draw ball detections if available
                if ball_result is not None and ball_result.count > 0:
                    import cv2
                    for box in ball_result.boxes.astype(int):
                        x1, y1, x2, y2 = box
                        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                        radius = max((x2 - x1) // 2, 5)
                        cv2.circle(annotated, (cx, cy), radius, (0, 255, 255), 2)
                        cv2.putText(annotated, "ball", (x1, y1 - 5),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

                # Draw pose skeletons if available
                if pose_result is not None and self.pose_estimator is not None:
                    annotated = self.pose_estimator.draw_poses(annotated, pose_result)

                # ── Step 7: Draw stats overlay ──────────────────
                stats = self.tracker.get_stats()
                annotated = self.annotator.draw_stats_overlay(
                    annotated,
                    frame_index=frame_idx,
                    active_tracks=tracks.count,
                    total_unique=stats.unique_tracks,
                    fps=current_fps,
                )

                # ── Step 8: Write output ────────────────────────
                if writer is not None:
                    writer.write_frame(annotated)

                # Save MOTChallenge format tracks
                if self.config.output.save_tracks:
                    self._mot_lines.extend(tracks.to_mot_format())

                # FPS calculation
                frame_count += 1
                fps_counter += 1
                if time.time() - fps_timer >= 1.0:
                    current_fps = fps_counter / (time.time() - fps_timer)
                    fps_counter = 0
                    fps_timer = time.time()

                # Progress logging
                if frame_count % 100 == 0:
                    elapsed = time.time() - start_time
                    progress = (
                        frame_idx / self.video_info.total_frames * 100
                        if self.video_info.total_frames > 0
                        else 0
                    )
                    logger.info(
                        f"Frame {frame_idx}/{self.video_info.total_frames} "
                        f"({progress:.1f}%) | "
                        f"Active tracks: {tracks.count} | "
                        f"Unique IDs: {stats.unique_tracks} | "
                        f"FPS: {current_fps:.1f} | "
                        f"Elapsed: {elapsed:.1f}s"
                    )

        finally:
            if writer is not None:
                writer.release()

        # ── Post-processing ─────────────────────────────────────
        total_time = time.time() - start_time
        avg_fps = frame_count / total_time if total_time > 0 else 0

        # Save MOTChallenge tracks
        if self.config.output.save_tracks and self._mot_lines:
            tracks_path = self.run_dir / "tracks.txt"
            with open(tracks_path, "w") as f:
                f.write("\n".join(self._mot_lines))
            logger.info(f"Tracks saved: {tracks_path}")

        # Save run summary
        self._save_summary(frame_count, total_time, avg_fps)

        # Final stats
        stats = self.tracker.get_stats()
        logger.info("=" * 60)
        logger.info("PIPELINE COMPLETE")
        logger.info(f"  Frames processed:  {frame_count}")
        logger.info(f"  Total time:        {total_time:.1f}s")
        logger.info(f"  Average FPS:       {avg_fps:.1f}")
        logger.info(f"  Unique track IDs:  {stats.unique_tracks}")
        logger.info(f"  Total detections:  {stats.total_detections}")
        logger.info(f"  Output directory:  {self.run_dir}")
        logger.info("=" * 60)

        return self.run_dir

    def _save_summary(
        self, frame_count: int, total_time: float, avg_fps: float
    ) -> None:
        """Save a JSON summary of the run."""
        import json

        stats = self.tracker.get_stats()
        summary = {
            "video": {
                "path": self.config.input.video_path,
                "resolution": f"{self.video_info.width}x{self.video_info.height}",
                "fps": self.video_info.fps,
                "total_frames": self.video_info.total_frames,
            },
            "processing": {
                "frames_processed": frame_count,
                "total_time_seconds": round(total_time, 2),
                "average_fps": round(avg_fps, 2),
            },
            "tracking": {
                "algorithm": self.config.tracker.algorithm,
                "unique_track_ids": stats.unique_tracks,
                "total_detections": stats.total_detections,
                "reid_enabled": self.reid.is_enabled,
                "team_classification_enabled": self.team_classifier.is_enabled,
            },
            "config": {
                "detector_model": self.config.detector.model,
                "imgsz": self.config.detector.imgsz,
                "confidence": self.config.detector.confidence,
                "track_buffer": self.config.tracker.track_buffer,
            },
        }

        summary_path = self.run_dir / "summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        logger.info(f"Summary saved: {summary_path}")
