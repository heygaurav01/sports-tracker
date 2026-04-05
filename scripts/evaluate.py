"""
Evaluation Script — compute MOT metrics (MOTA, MOTP, IDF1, ID Switches).

Compares tracked output (MOTChallenge format) against ground truth annotations.

Usage:
    python scripts/evaluate.py \
        --gt data/annotations/gt.txt \
        --pred outputs/20260405_143022_match/tracks.txt

Requires: pip install motmetrics
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


def load_mot_file(filepath: str | Path) -> dict[int, list]:
    """
    Load a MOTChallenge format file.

    Format per line: <frame>, <id>, <x>, <y>, <w>, <h>, <conf>, -1, -1, -1

    Returns:
        Dict mapping frame_id → list of (track_id, x, y, w, h, conf).
    """
    data: dict[int, list] = {}
    with open(filepath) as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 7:
                continue

            frame_id = int(parts[0])
            track_id = int(parts[1])
            x = float(parts[2])
            y = float(parts[3])
            w = float(parts[4])
            h = float(parts[5])
            conf = float(parts[6])

            if frame_id not in data:
                data[frame_id] = []
            data[frame_id].append((track_id, x, y, w, h, conf))

    return data


def compute_iou_matrix(
    boxes_a: np.ndarray,
    boxes_b: np.ndarray,
) -> np.ndarray:
    """
    Compute pairwise IoU between two sets of boxes.

    Args:
        boxes_a: (M, 4) in [x, y, w, h] format.
        boxes_b: (N, 4) in [x, y, w, h] format.

    Returns:
        (M, N) IoU matrix.
    """
    # Convert [x, y, w, h] → [x1, y1, x2, y2]
    a = boxes_a.copy()
    a[:, 2] += a[:, 0]
    a[:, 3] += a[:, 1]

    b = boxes_b.copy()
    b[:, 2] += b[:, 0]
    b[:, 3] += b[:, 1]

    # Intersection
    x1 = np.maximum(a[:, 0:1], b[:, 0:1].T)
    y1 = np.maximum(a[:, 1:2], b[:, 1:2].T)
    x2 = np.minimum(a[:, 2:3], b[:, 2:3].T)
    y2 = np.minimum(a[:, 3:4], b[:, 3:4].T)

    intersection = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)

    # Union
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - intersection

    return intersection / np.maximum(union, 1e-6)


def evaluate(gt_path: str, pred_path: str, iou_threshold: float = 0.5) -> dict:
    """
    Compute MOT metrics using py-motmetrics.

    Metrics computed:
      - MOTA: Multi-Object Tracking Accuracy
      - MOTP: Multi-Object Tracking Precision
      - IDF1: ID F1 Score
      - num_switches: Number of ID switches

    Args:
        gt_path:       Path to ground truth MOTChallenge file.
        pred_path:     Path to predicted tracks MOTChallenge file.
        iou_threshold: IoU threshold for matching (default 0.5).

    Returns:
        Dictionary of metric names → values.
    """
    try:
        import motmetrics as mm
    except ImportError:
        logger.error("motmetrics not installed. Run: pip install motmetrics")
        sys.exit(1)

    gt_data = load_mot_file(gt_path)
    pred_data = load_mot_file(pred_path)

    # Get all frame IDs
    all_frames = sorted(set(gt_data.keys()) | set(pred_data.keys()))

    acc = mm.MOTAccumulator(auto_id=True)

    for frame_id in all_frames:
        gt_entries = gt_data.get(frame_id, [])
        pred_entries = pred_data.get(frame_id, [])

        gt_ids = [e[0] for e in gt_entries]
        pred_ids = [e[0] for e in pred_entries]

        gt_boxes = np.array([[e[1], e[2], e[3], e[4]] for e in gt_entries])
        pred_boxes = np.array([[e[1], e[2], e[3], e[4]] for e in pred_entries])

        # Compute distance matrix (1 - IoU)
        if len(gt_boxes) > 0 and len(pred_boxes) > 0:
            iou_matrix = compute_iou_matrix(gt_boxes, pred_boxes)
            distance_matrix = 1 - iou_matrix
            # Mask out pairs below IoU threshold
            distance_matrix[distance_matrix > (1 - iou_threshold)] = np.nan
        else:
            distance_matrix = np.empty((len(gt_boxes), len(pred_boxes)))
            distance_matrix[:] = np.nan

        acc.update(gt_ids, pred_ids, distance_matrix)

    # Compute metrics
    mh = mm.metrics.create()
    summary = mh.compute(
        acc,
        metrics=["mota", "motp", "idf1", "num_switches", "mostly_tracked",
                 "partially_tracked", "mostly_lost", "num_fragmentations",
                 "precision", "recall"],
        name="tracker",
    )

    # Print formatted results
    print("\n" + "=" * 60)
    print("TRACKING EVALUATION RESULTS")
    print("=" * 60)
    print(mm.io.render_summary(summary, namemap=mm.io.motchallenge_metric_names))
    print("=" * 60)

    # Return as dict
    results = {}
    for metric in summary.columns:
        results[metric] = float(summary[metric].iloc[0])

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate tracking results against ground truth."
    )
    parser.add_argument(
        "--gt", required=True, help="Path to ground truth file (MOTChallenge format)"
    )
    parser.add_argument(
        "--pred", required=True, help="Path to predicted tracks file"
    )
    parser.add_argument(
        "--iou-threshold", type=float, default=0.5,
        help="IoU threshold for matching (default: 0.5)"
    )

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    evaluate(args.gt, args.pred, args.iou_threshold)


if __name__ == "__main__":
    main()
