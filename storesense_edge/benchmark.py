"""Offline annotated-video benchmark for StoreSense; never exports video frames."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from core import (CrossingCounter, evaluate_deadband_sweep,
                  evaluate_directional_counts, evaluate_frames, latency_summary)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark a local YOLO/TensorRT model on a video")
    parser.add_argument("--video", required=True, help="Local test video (not copied by this tool)")
    parser.add_argument("--model", required=True, help="Local YOLO weights or TensorRT .engine path")
    parser.add_argument("--ground-truth", help="JSON annotations: {frames:[{frame:int, boxes:[[x1,y1,x2,y2],...]}]}")
    parser.add_argument("--output-dir", default="./benchmark-results")
    parser.add_argument("--confidence", type=float, default=0.35)
    parser.add_argument("--device", default=None, help="Ultralytics device, for example 0 or cpu")
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--line-axis", choices=["x", "y"], default="x")
    parser.add_argument("--line-ratio", type=float, default=0.5)
    parser.add_argument("--line-deadband", type=float, default=0.02,
                        help="Deadband used for the primary count result (fraction of frame extent)")
    parser.add_argument("--deadband-sweep",
                        help="Optional comma-separated candidates, e.g. 0,0.01,0.02,0.03,0.05")
    args = parser.parse_args()

    if not 0.0 <= args.line_deadband < 0.5:
        parser.error("--line-deadband must be between 0 (inclusive) and 0.5")
    if not 0.0 < args.line_ratio < 1.0:
        parser.error("--line-ratio must be between 0 and 1")
    deadband_candidates = [args.line_deadband]
    if args.deadband_sweep:
        try:
            deadband_candidates.extend(float(value.strip())
                                       for value in args.deadband_sweep.split(","))
        except ValueError:
            parser.error("--deadband-sweep must be comma-separated numbers")
        if any(not 0.0 <= value < 0.5 for value in deadband_candidates):
            parser.error("all deadband candidates must be between 0 (inclusive) and 0.5")
        if len(set(deadband_candidates)) > 20:
            parser.error("at most 20 unique deadband candidates are supported")
    sweep_enabled = len(set(deadband_candidates)) > 1

    import cv2
    from ultralytics import YOLO

    video = Path(args.video)
    model_path = Path(args.model)
    if not video.is_file():
        parser.error(f"video not found: {video}")
    if not model_path.is_file():
        parser.error(f"model not found: {model_path}")
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        parser.error("could not open video")

    model = YOLO(str(model_path), task="detect")
    predictions: list[dict] = []
    latencies: list[float] = []
    counter_frames: list[tuple[list[list[float]], int, int]] = []
    primary_counter = CrossingCounter(
        axis=args.line_axis, line_ratio=args.line_ratio,
        line_deadband=args.line_deadband,
    )
    primary_counts = {"in": 0, "out": 0}
    frame_index = 0
    wall_start = time.perf_counter()
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            started = time.perf_counter()
            options = {"conf": args.confidence, "classes": [0], "verbose": False}
            if args.device:
                options["device"] = args.device
            result = model.predict(frame, **options)[0]
            boxes = result.boxes.xyxy.cpu().tolist() if result.boxes is not None and len(result.boxes) else []
            # Accessing CPU coordinates synchronizes asynchronous GPU/TensorRT work.
            latencies.append((time.perf_counter() - started) * 1000.0)
            predictions.append({"frame": frame_index, "boxes": boxes})
            height, width = frame.shape[:2]
            for event in primary_counter.update(boxes, width, height):
                primary_counts[event] += 1
            if sweep_enabled:
                counter_frames.append((boxes, width, height))
            frame_index += 1
            del result, boxes, frame
    finally:
        capture.release()
    wall_seconds = time.perf_counter() - wall_start

    annotations = None
    if args.ground_truth:
        with open(args.ground_truth, encoding="utf-8") as f:
            annotations = json.load(f)
        if not isinstance(annotations, dict) or not isinstance(annotations.get("frames"), list):
            parser.error("ground-truth JSON must contain a frames array")
    expected_counts = annotations.get("expected_counts") if annotations else None
    if not isinstance(expected_counts, dict):
        expected_counts = None
    if sweep_enabled:
        deadband_results = evaluate_deadband_sweep(
            counter_frames, deadband_candidates, axis=args.line_axis,
            line_ratio=args.line_ratio, expected_counts=expected_counts,
        )
        primary_result = next(
            result for result in deadband_results
            if result["line_deadband"] == args.line_deadband
        )
    else:
        primary_result = {
            "line_deadband": args.line_deadband,
            "directional_counts_predicted": primary_counts,
        }
        if expected_counts is not None:
            primary_result["directional_count_evaluation"] = evaluate_directional_counts(
                expected_counts, primary_counts
            )
        deadband_results = [primary_result]

    report = {
        "model": model_path.name,
        "confidence": args.confidence,
        "line_axis": args.line_axis,
        "line_ratio": args.line_ratio,
        "line_deadband": args.line_deadband,
        "frames_processed": frame_index,
        "wall_seconds": round(wall_seconds, 6),
        "video_fps": round(frame_index / wall_seconds, 3) if wall_seconds else None,
        "inference_latency": latency_summary(latencies),
        "accuracy": None,
        "directional_counts_predicted": primary_counts,
        "directional_count_evaluation": primary_result.get("directional_count_evaluation"),
        "deadband_sweep": deadband_results,
        "measurement_note": "Measured on the machine/device that ran this command; not a Jetson result unless run on Jetson.",
        "calibration_note": "Compare candidates across multiple representative clips; the lowest error on one clip may overfit that clip.",
        "privacy_note": "The tool never writes or exports frames/video. Prediction boxes are local development artifacts; do not upload them.",
    }
    if args.ground_truth:
        report["accuracy"] = evaluate_frames(annotations["frames"], predictions, args.iou)

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "predictions.json").write_text(json.dumps({"frames": predictions}, ensure_ascii=False), encoding="utf-8")
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
