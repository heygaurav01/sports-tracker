"""
Configuration loader — reads YAML configs into typed dictionaries.
"""

from __future__ import annotations

import yaml
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


# ── Dataclasses for type-safe config access ──────────────────

@dataclass
class DetectorConfig:
    model: str = "yolov8m.pt"
    imgsz: int = 1280
    confidence: float = 0.25
    iou_nms: float = 0.45
    classes: list[int] = field(default_factory=lambda: [0])
    half: bool = True
    device: str = "auto"


@dataclass
class TrackerConfig:
    algorithm: str = "bytetrack"
    config_path: str | None = None
    track_high_thresh: float = 0.35
    track_low_thresh: float = 0.1
    new_track_thresh: float = 0.5
    track_buffer: int = 60
    match_thresh: float = 0.75
    gmc_method: str = "sparseOptFlow"
    proximity_thresh: float = 0.5
    appearance_thresh: float = 0.25
    with_reid: bool = False


@dataclass
class ReIDConfig:
    enabled: bool = False
    embedder: str = "mobilenet"
    max_cosine_distance: float = 0.3
    nn_budget: int = 100


@dataclass
class TeamClassificationConfig:
    enabled: bool = False
    method: str = "kmeans_hsv"
    n_clusters: int = 3


@dataclass
class BallDetectionConfig:
    enabled: bool = False
    model: str = "yolov8m.pt"
    sahi_enabled: bool = True
    slice_height: int = 640
    slice_width: int = 640
    overlap_ratio: float = 0.2
    confidence: float = 0.3


@dataclass
class VisualizationConfig:
    draw_boxes: bool = True
    draw_labels: bool = True
    draw_traces: bool = True
    trace_length_sec: float = 3.0
    box_thickness: int = 2
    text_scale: float = 0.5
    show_confidence: bool = False
    show_team_color: bool = False


@dataclass
class OutputConfig:
    save_video: bool = True
    save_tracks: bool = True
    output_dir: str = "outputs"
    video_codec: str = "mp4v"


@dataclass
class EvaluationConfig:
    enabled: bool = False
    gt_path: str | None = None
    metrics: list[str] = field(
        default_factory=lambda: ["mota", "motp", "idf1", "num_switches"]
    )


@dataclass
class PoseEstimationConfig:
    enabled: bool = False
    model: str = "yolov8m-pose.pt"
    confidence: float = 0.25


@dataclass
class InputConfig:
    video_path: str = "data/raw/match.mp4"
    start_frame: int = 0
    end_frame: int = -1
    frame_skip: int = 0


@dataclass
class PipelineConfig:
    input: InputConfig = field(default_factory=InputConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    reid: ReIDConfig = field(default_factory=ReIDConfig)
    team_classification: TeamClassificationConfig = field(
        default_factory=TeamClassificationConfig
    )
    ball_detection: BallDetectionConfig = field(default_factory=BallDetectionConfig)
    pose_estimation: PoseEstimationConfig = field(default_factory=PoseEstimationConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)


# ── Loader ───────────────────────────────────────────────────

def _dict_to_dataclass(cls: type, data: dict[str, Any]) -> Any:
    """Recursively convert a dict to a dataclass, ignoring unknown keys."""
    if not isinstance(data, dict):
        return data
    valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
    filtered = {k: v for k, v in data.items() if k in valid_fields}
    return cls(**filtered)


def load_config(config_path: str | Path) -> PipelineConfig:
    """Load pipeline configuration from a YAML file."""
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path) as f:
        raw = yaml.safe_load(f) or {}

    return PipelineConfig(
        input=_dict_to_dataclass(InputConfig, raw.get("input", {})),
        detector=_dict_to_dataclass(DetectorConfig, raw.get("detector", {})),
        tracker=_dict_to_dataclass(TrackerConfig, raw.get("tracker", {})),
        reid=_dict_to_dataclass(ReIDConfig, raw.get("reid", {})),
        team_classification=_dict_to_dataclass(
            TeamClassificationConfig, raw.get("team_classification", {})
        ),
        ball_detection=_dict_to_dataclass(
            BallDetectionConfig, raw.get("ball_detection", {})
        ),
        pose_estimation=_dict_to_dataclass(
            PoseEstimationConfig, raw.get("pose_estimation", {})
        ),
        visualization=_dict_to_dataclass(
            VisualizationConfig, raw.get("visualization", {})
        ),
        output=_dict_to_dataclass(OutputConfig, raw.get("output", {})),
        evaluation=_dict_to_dataclass(
            EvaluationConfig, raw.get("evaluation", {})
        ),
    )
