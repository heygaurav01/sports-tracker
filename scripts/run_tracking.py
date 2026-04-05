#!/usr/bin/env python3
"""
CLI Entry Point — run the multi-object tracking pipeline.

Usage:
    # Default config
    python scripts/run_tracking.py

    # Custom config
    python scripts/run_tracking.py --config configs/pipeline.yaml

    # Override specific settings
    python scripts/run_tracking.py --video data/raw/match.mp4 --model yolov8l.pt

    # Enable all features
    python scripts/run_tracking.py --video match.mp4 --reid --teams --ball
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / "src"))

from sports_tracker.utils.config import load_config, PipelineConfig
from sports_tracker.pipeline import TrackingPipeline


def setup_logging(verbose: bool = False) -> None:
    """Configure logging with clean formatting."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    # Suppress noisy third-party loggers
    logging.getLogger("ultralytics").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Multi-Object Detection and Persistent ID Tracking",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/run_tracking.py --video match.mp4
  python scripts/run_tracking.py --video match.mp4 --model yolov8l.pt --tracker botsort
  python scripts/run_tracking.py --video match.mp4 --reid --teams
  python scripts/run_tracking.py --config configs/pipeline.yaml --verbose
        """,
    )

    # Input
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to pipeline config YAML (default: configs/pipeline.yaml)"
    )
    parser.add_argument(
        "--video", type=str, default=None,
        help="Input video path (overrides config)"
    )

    # Detector overrides
    parser.add_argument(
        "--model", type=str, default=None,
        help="YOLO model (yolov8n/s/m/l/x.pt)"
    )
    parser.add_argument(
        "--imgsz", type=int, default=None,
        help="Input resolution (640, 1280, 1920)"
    )
    parser.add_argument(
        "--conf", type=float, default=None,
        help="Detection confidence threshold"
    )
    parser.add_argument(
        "--device", type=str, default=None,
        help="Device: auto, cpu, mps, 0, 1, ..."
    )

    # Tracker overrides
    parser.add_argument(
        "--tracker", type=str, choices=["bytetrack", "botsort"],
        default=None, help="Tracking algorithm"
    )
    parser.add_argument(
        "--track-buffer", type=int, default=None,
        help="Frames to keep lost tracks alive"
    )

    # Feature flags
    parser.add_argument(
        "--reid", action="store_true",
        help="Enable DeepSORT Re-ID tracking"
    )
    parser.add_argument(
        "--teams", action="store_true",
        help="Enable team classification by jersey color"
    )
    parser.add_argument(
        "--ball", action="store_true",
        help="Enable ball detection (requires SAHI)"
    )
    parser.add_argument(
        "--pose", action="store_true",
        help="Enable pose estimation (YOLOv8-pose)"
    )

    # Output
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Output directory (default: outputs/)"
    )
    parser.add_argument(
        "--no-video", action="store_true",
        help="Skip output video generation"
    )

    # Misc
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Enable debug logging"
    )

    return parser.parse_args()


def apply_overrides(config: PipelineConfig, args: argparse.Namespace) -> None:
    """Apply CLI argument overrides to the config."""
    if args.video:
        config.input.video_path = args.video
    if args.model:
        config.detector.model = args.model
    if args.imgsz:
        config.detector.imgsz = args.imgsz
    if args.conf:
        config.detector.confidence = args.conf
    if args.device:
        config.detector.device = args.device
    if args.tracker:
        config.tracker.algorithm = args.tracker
    if args.track_buffer:
        config.tracker.track_buffer = args.track_buffer
    if args.reid:
        config.reid.enabled = True
    if args.teams:
        config.team_classification.enabled = True
    if args.ball:
        config.ball_detection.enabled = True
    if args.pose:
        config.pose_estimation.enabled = True
    if args.output_dir:
        config.output.output_dir = args.output_dir
    if args.no_video:
        config.output.save_video = False


def main() -> None:
    args = parse_args()
    setup_logging(args.verbose)

    logger = logging.getLogger("sports_tracker")

    # Load config
    config_path = args.config or project_root / "configs" / "pipeline.yaml"
    if Path(config_path).exists():
        config = load_config(config_path)
        logger.info(f"Config loaded: {config_path}")
    else:
        logger.info("No config file found, using defaults.")
        config = PipelineConfig()

    # Apply CLI overrides
    apply_overrides(config, args)

    # Validate input
    video_path = Path(config.input.video_path)
    if not video_path.exists():
        logger.error(f"Video not found: {video_path}")
        logger.info("Place your video in data/raw/ or specify --video <path>")
        sys.exit(1)

    # Run pipeline
    logger.info(f"Input video:  {config.input.video_path}")
    logger.info(f"Detector:     {config.detector.model} @ {config.detector.imgsz}px")
    logger.info(f"Tracker:      {config.tracker.algorithm}")
    logger.info(f"Re-ID:        {'ON' if config.reid.enabled else 'OFF'}")
    logger.info(f"Teams:        {'ON' if config.team_classification.enabled else 'OFF'}")
    logger.info(f"Ball detect:  {'ON' if config.ball_detection.enabled else 'OFF'}")
    logger.info(f"Pose estim:   {'ON' if config.pose_estimation.enabled else 'OFF'}")

    pipeline = TrackingPipeline(config)
    output_dir = pipeline.run()

    logger.info(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
