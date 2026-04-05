#!/usr/bin/env python3
"""
Performance Optimization Script — export models to faster formats.

Supported export formats:
  - ONNX:      Cross-platform, CPU/GPU, ~1.2-1.5x faster than PyTorch
  - TensorRT:  NVIDIA GPU only, ~1.5-2.5x faster than PyTorch (fastest)
  - OpenVINO:  Intel CPU/GPU, optimized for Intel hardware
  - CoreML:    Apple Silicon (M1/M2/M3), optimized for macOS/iOS

FP16 (half precision):
  - Halves memory usage with negligible accuracy loss (<0.5% mAP drop)
  - Doubles throughput on GPUs with tensor cores (RTX 30xx/40xx, A100)

Usage:
    # Export to ONNX (most compatible)
    python scripts/optimize_model.py --model yolov8m.pt --format onnx

    # Export to TensorRT FP16 (fastest, NVIDIA only)
    python scripts/optimize_model.py --model yolov8m.pt --format engine --half

    # Export pose model to ONNX
    python scripts/optimize_model.py --model yolov8m-pose.pt --format onnx

    # Benchmark original vs exported model
    python scripts/optimize_model.py --model yolov8m.pt --benchmark
"""

from __future__ import annotations

import argparse
import logging
import time
import sys
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# Format info: name → (file extension, description)
EXPORT_FORMATS = {
    "onnx":    (".onnx",    "ONNX — cross-platform, CPU/GPU"),
    "engine":  (".engine",  "TensorRT — NVIDIA GPU, fastest"),
    "openvino": ("_openvino_model/", "OpenVINO — Intel CPU/GPU"),
    "coreml":  (".mlpackage", "CoreML — Apple Silicon"),
    "torchscript": (".torchscript", "TorchScript — PyTorch native"),
}


def export_model(
    model_path: str,
    export_format: str,
    half: bool = False,
    imgsz: int = 1280,
    simplify: bool = True,
) -> str:
    """
    Export a YOLO model to an optimized format.

    Args:
        model_path:    Path to the .pt model file.
        export_format: Target format (onnx, engine, openvino, coreml, torchscript).
        half:          Use FP16 quantization (recommended for GPU).
        imgsz:         Input image size for the exported model.
        simplify:      Simplify ONNX graph (reduces nodes, faster inference).

    Returns:
        Path to the exported model file.
    """
    from ultralytics import YOLO

    model = YOLO(model_path)

    logger.info(f"Exporting {model_path} → {export_format}")
    logger.info(f"  FP16: {half}, imgsz: {imgsz}, simplify: {simplify}")

    export_path = model.export(
        format=export_format,
        half=half,
        imgsz=imgsz,
        simplify=simplify,
    )

    logger.info(f"Export complete: {export_path}")
    return str(export_path)


def benchmark_model(
    model_path: str,
    imgsz: int = 1280,
    n_warmup: int = 10,
    n_iterations: int = 100,
) -> dict:
    """
    Benchmark a model's inference speed.

    Args:
        model_path:    Path to model (.pt, .onnx, .engine, etc.)
        imgsz:         Input resolution.
        n_warmup:      Warmup iterations (not timed).
        n_iterations:  Timed iterations.

    Returns:
        Dict with timing statistics.
    """
    from ultralytics import YOLO

    model = YOLO(model_path)
    dummy_frame = np.random.randint(0, 255, (imgsz, imgsz, 3), dtype=np.uint8)

    # Warmup
    logger.info(f"Warming up ({n_warmup} iterations)...")
    for _ in range(n_warmup):
        model(dummy_frame, verbose=False)

    # Benchmark
    logger.info(f"Benchmarking ({n_iterations} iterations)...")
    times = []
    for _ in range(n_iterations):
        start = time.perf_counter()
        model(dummy_frame, verbose=False)
        elapsed = (time.perf_counter() - start) * 1000  # ms
        times.append(elapsed)

    times = np.array(times)
    results = {
        "model": model_path,
        "imgsz": imgsz,
        "iterations": n_iterations,
        "mean_ms": float(np.mean(times)),
        "median_ms": float(np.median(times)),
        "std_ms": float(np.std(times)),
        "min_ms": float(np.min(times)),
        "max_ms": float(np.max(times)),
        "fps": float(1000.0 / np.mean(times)),
    }

    logger.info(f"\n{'=' * 50}")
    logger.info(f"BENCHMARK RESULTS: {model_path}")
    logger.info(f"{'=' * 50}")
    logger.info(f"  Mean:    {results['mean_ms']:.1f} ms")
    logger.info(f"  Median:  {results['median_ms']:.1f} ms")
    logger.info(f"  Std:     {results['std_ms']:.1f} ms")
    logger.info(f"  Min:     {results['min_ms']:.1f} ms")
    logger.info(f"  Max:     {results['max_ms']:.1f} ms")
    logger.info(f"  FPS:     {results['fps']:.1f}")
    logger.info(f"{'=' * 50}")

    return results


def compare_models(
    original_path: str,
    exported_path: str,
    imgsz: int = 1280,
    n_iterations: int = 50,
) -> None:
    """Benchmark and compare original vs exported model."""
    logger.info("Benchmarking ORIGINAL model...")
    original_results = benchmark_model(original_path, imgsz, n_iterations=n_iterations)

    logger.info("Benchmarking EXPORTED model...")
    exported_results = benchmark_model(exported_path, imgsz, n_iterations=n_iterations)

    speedup = original_results["mean_ms"] / exported_results["mean_ms"]

    logger.info(f"\n{'=' * 50}")
    logger.info("COMPARISON")
    logger.info(f"{'=' * 50}")
    logger.info(f"  Original:  {original_results['mean_ms']:.1f} ms ({original_results['fps']:.1f} FPS)")
    logger.info(f"  Exported:  {exported_results['mean_ms']:.1f} ms ({exported_results['fps']:.1f} FPS)")
    logger.info(f"  Speedup:   {speedup:.2f}x")
    logger.info(f"{'=' * 50}")


def main():
    parser = argparse.ArgumentParser(
        description="Export and benchmark YOLO models for optimized inference.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/optimize_model.py --model yolov8m.pt --format onnx
  python scripts/optimize_model.py --model yolov8m.pt --format engine --half
  python scripts/optimize_model.py --model yolov8m.pt --benchmark
  python scripts/optimize_model.py --model yolov8m.pt --format onnx --half --compare
        """,
    )

    parser.add_argument(
        "--model", type=str, default="yolov8m.pt",
        help="Input model path (.pt file)"
    )
    parser.add_argument(
        "--format", type=str, choices=list(EXPORT_FORMATS.keys()),
        default=None, help="Export format"
    )
    parser.add_argument(
        "--half", action="store_true",
        help="Export with FP16 quantization"
    )
    parser.add_argument(
        "--imgsz", type=int, default=1280,
        help="Input image size (default: 1280)"
    )
    parser.add_argument(
        "--benchmark", action="store_true",
        help="Benchmark the model (no export)"
    )
    parser.add_argument(
        "--compare", action="store_true",
        help="Export and compare speed vs original"
    )
    parser.add_argument(
        "--iterations", type=int, default=100,
        help="Benchmark iterations (default: 100)"
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.benchmark:
        benchmark_model(args.model, args.imgsz, n_iterations=args.iterations)
    elif args.format:
        exported = export_model(
            args.model, args.format,
            half=args.half, imgsz=args.imgsz,
        )
        if args.compare:
            compare_models(args.model, exported, args.imgsz, n_iterations=args.iterations)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
