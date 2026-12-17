"""Privacy-conscious counting and evaluation helpers for StoreSense."""
from __future__ import annotations

from dataclasses import dataclass
from math import hypot
from typing import Iterable, Sequence

Box = Sequence[float]


def box_center(box: Box) -> tuple[float, float]:
    x1, y1, x2, y2 = map(float, box[:4])
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


@dataclass
class _Track:
    center: tuple[float, float]
    side: int
    last_seen: int


class CrossingCounter:
    """Ephemeral centroid tracker that emits only anonymous line-crossing events.

    Track IDs exist only in this process's RAM and are never returned or persisted.
    ``axis='x'`` defines a vertical line; left-to-right is ``in``. ``axis='y'``
    defines a horizontal line; top-to-bottom is ``in``. A small deadband around
    the line prevents detection jitter from repeatedly flipping crossing events.
    """

    def __init__(self, axis: str = "x", line_ratio: float = 0.5,
                 max_distance: float = 80.0, max_age: int = 20,
                 line_deadband: float = 0.02) -> None:
        if axis not in {"x", "y"}:
            raise ValueError("axis must be 'x' or 'y'")
        if not 0.0 < line_ratio < 1.0:
            raise ValueError("line_ratio must be between 0 and 1")
        if not 0.0 <= line_deadband < 0.5:
            raise ValueError("line_deadband must be between 0 (inclusive) and 0.5")
        self.axis = axis
        self.line_ratio = line_ratio
        self.line_deadband = line_deadband
        self.max_distance = max_distance
        self.max_age = max_age
        self._tracks: dict[int, _Track] = {}
        self._next_id = 1
        self._frame = 0

    def _side(self, center: tuple[float, float], width: int, height: int) -> int:
        coordinate = center[0] if self.axis == "x" else center[1]
        extent = width if self.axis == "x" else height
        ratio = coordinate / extent
        lower = max(0.0, self.line_ratio - self.line_deadband / 2)
        upper = min(1.0, self.line_ratio + self.line_deadband / 2)
        if ratio < lower:
            return -1
        if ratio > upper:
            return 1
        return 0

    def update(self, boxes: Iterable[Box], width: int, height: int) -> list[str]:
        self._frame += 1
        centers = [box_center(box) for box in boxes]
        candidates: list[tuple[float, int, int]] = []
        for track_id, track in self._tracks.items():
            if self._frame - track.last_seen > self.max_age:
                continue
            for index, center in enumerate(centers):
                distance = hypot(center[0] - track.center[0], center[1] - track.center[1])
                if distance <= self.max_distance:
                    candidates.append((distance, track_id, index))
        candidates.sort()

        assigned_tracks: set[int] = set()
        assigned_boxes: set[int] = set()
        matches: list[tuple[int, int]] = []
        for _, track_id, index in candidates:
            if track_id not in assigned_tracks and index not in assigned_boxes:
                assigned_tracks.add(track_id)
                assigned_boxes.add(index)
                matches.append((track_id, index))

        events: list[str] = []
        for track_id, index in matches:
            track = self._tracks[track_id]
            center = centers[index]
            side = self._side(center, width, height)
            if side and track.side and side != track.side:
                events.append("in" if track.side < side else "out")
            track.center = center
            if side:
                track.side = side
            track.last_seen = self._frame

        for index, center in enumerate(centers):
            if index not in assigned_boxes:
                self._tracks[self._next_id] = _Track(
                    center=center,
                    side=self._side(center, width, height),
                    last_seen=self._frame,
                )
                self._next_id += 1

        expired = [tid for tid, track in self._tracks.items()
                   if self._frame - track.last_seen > self.max_age]
        for track_id in expired:
            del self._tracks[track_id]
        return events


def iou(a: Box, b: Box) -> float:
    ax1, ay1, ax2, ay2 = map(float, a[:4])
    bx1, by1, bx2, by2 = map(float, b[:4])
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    intersection = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def evaluate_frames(ground_truth: list[dict], predictions: list[dict],
                    iou_threshold: float = 0.5) -> dict:
    """Evaluate frame-level person boxes; frame rows use ``frame`` and ``boxes``."""
    gt_by_frame = {int(row["frame"]): row.get("boxes", []) for row in ground_truth}
    pred_by_frame = {int(row["frame"]): row.get("boxes", []) for row in predictions}
    # Only annotated frames are scored; sparse labels must not imply empty scenes.
    frame_ids = sorted(gt_by_frame)
    tp = fp = fn = absolute_count_error = exact_count_frames = 0
    for frame_id in frame_ids:
        truths = gt_by_frame.get(frame_id, [])
        preds = pred_by_frame.get(frame_id, [])
        absolute_count_error += abs(len(truths) - len(preds))
        exact_count_frames += int(len(truths) == len(preds))
        pairs = sorted(
            ((iou(g, p), gi, pi) for gi, g in enumerate(truths)
             for pi, p in enumerate(preds) if iou(g, p) >= iou_threshold),
            reverse=True,
        )
        used_g: set[int] = set()
        used_p: set[int] = set()
        for _, gi, pi in pairs:
            if gi not in used_g and pi not in used_p:
                used_g.add(gi)
                used_p.add(pi)
        tp += len(used_g)
        fn += len(truths) - len(used_g)
        fp += len(preds) - len(used_p)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    frame_count = len(frame_ids)
    return {
        "iou_threshold": iou_threshold,
        "frames_evaluated": frame_count,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "count_mae_people_per_frame": round(absolute_count_error / frame_count, 4) if frame_count else None,
        "exact_count_frame_rate": round(exact_count_frames / frame_count, 4) if frame_count else None,
    }


def evaluate_directional_counts(expected: dict, actual: dict) -> dict:
    """Compare manually counted clip totals with predicted in/out crossings."""
    errors = {direction: abs(int(expected.get(direction, 0)) - int(actual.get(direction, 0)))
              for direction in ("in", "out")}
    return {
        "expected": {direction: int(expected.get(direction, 0)) for direction in ("in", "out")},
        "predicted": {direction: int(actual.get(direction, 0)) for direction in ("in", "out")},
        "absolute_error": errors,
        "directional_count_mae_people": round(sum(errors.values()) / 2, 4),
        "exact_both_directions": errors["in"] == 0 and errors["out"] == 0,
    }


def evaluate_deadband_sweep(frame_detections: Iterable[tuple[Iterable[Box], int, int]],
                            deadbands: Iterable[float], axis: str = "x",
                            line_ratio: float = 0.5,
                            expected_counts: dict | None = None,
                            max_distance: float = 80.0,
                            max_age: int = 20) -> list[dict]:
    """Replay detections through independent counters for each deadband value."""
    candidates = sorted({float(value) for value in deadbands})
    if not candidates:
        raise ValueError("at least one deadband candidate is required")
    counters = {
        value: CrossingCounter(axis=axis, line_ratio=line_ratio,
                               max_distance=max_distance, max_age=max_age,
                               line_deadband=value)
        for value in candidates
    }
    totals = {value: {"in": 0, "out": 0} for value in candidates}
    for boxes, width, height in frame_detections:
        for value, counter in counters.items():
            for event in counter.update(boxes, width, height):
                totals[value][event] += 1
    results = []
    for value in candidates:
        row = {
            "line_deadband": value,
            "directional_counts_predicted": totals[value],
        }
        if expected_counts is not None:
            row["directional_count_evaluation"] = evaluate_directional_counts(
                expected_counts, totals[value]
            )
        results.append(row)
    return results


def percentile(values: Iterable[float], percent: float) -> float | None:
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return None
    if not 0 <= percent <= 100:
        raise ValueError("percent must be between 0 and 100")
    index = max(0, min(len(ordered) - 1, int((percent / 100) * len(ordered) + 0.999999) - 1))
    return round(ordered[index], 3)


def latency_summary(samples_ms: Iterable[float]) -> dict:
    samples = list(samples_ms)
    return {
        "samples": len(samples),
        "mean_ms": round(sum(samples) / len(samples), 3) if samples else None,
        "p50_ms": percentile(samples, 50),
        "p95_ms": percentile(samples, 95),
        "max_ms": round(max(samples), 3) if samples else None,
    }
