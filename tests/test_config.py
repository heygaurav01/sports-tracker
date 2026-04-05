"""Tests for configuration loading."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from sports_tracker.utils.config import load_config, PipelineConfig


def test_load_default_config():
    """Test loading the default pipeline config."""
    config_path = Path(__file__).parent.parent / "configs" / "pipeline.yaml"
    config = load_config(config_path)

    assert isinstance(config, PipelineConfig)
    assert config.detector.model == "yolov8m.pt"
    assert config.detector.imgsz == 1280
    assert config.detector.confidence == 0.25
    assert config.detector.classes == [0]
    assert config.tracker.algorithm == "bytetrack"
    assert config.tracker.track_buffer == 60


def test_default_config():
    """Test creating a PipelineConfig with all defaults."""
    config = PipelineConfig()
    assert config.detector.model == "yolov8m.pt"
    assert config.tracker.track_high_thresh == 0.35
    assert config.reid.enabled is False
    assert config.team_classification.n_clusters == 3
    assert config.output.save_video is True


def test_config_overrides():
    """Test that manual overrides work."""
    config = PipelineConfig()
    config.detector.model = "yolov8x.pt"
    config.tracker.track_buffer = 120
    config.reid.enabled = True

    assert config.detector.model == "yolov8x.pt"
    assert config.tracker.track_buffer == 120
    assert config.reid.enabled is True


if __name__ == "__main__":
    test_load_default_config()
    test_default_config()
    test_config_overrides()
    print("All config tests passed!")
