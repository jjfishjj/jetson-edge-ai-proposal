"""Local-only StoreSense edge service. Raw frames are never saved or served."""
from __future__ import annotations

import argparse
import os
import sqlite3
import threading
import time
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path

from flask import Flask, jsonify, send_from_directory

from core import CrossingCounter, latency_summary

BASE_DIR = Path(__file__).resolve().parent


class AggregateDB:
    """Persist hour buckets only; schema intentionally has no image/track fields."""

    def __init__(self, filename: str) -> None:
        self.filename = filename
        Path(filename).parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.filename) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS hourly_counts (
                hour_local TEXT PRIMARY KEY,
                entered INTEGER NOT NULL DEFAULT 0,
                exited INTEGER NOT NULL DEFAULT 0,
                frames INTEGER NOT NULL DEFAULT 0,
                latency_sum_ms REAL NOT NULL DEFAULT 0,
                latency_samples INTEGER NOT NULL DEFAULT 0
            )""")

    @staticmethod
    def _hour() -> str:
        return datetime.now().astimezone().strftime("%Y-%m-%d %H:00")

    def add(self, entered: int, exited: int, frames: int, latency_sum_ms: float,
            latency_samples: int) -> None:
        with sqlite3.connect(self.filename, timeout=5) as db:
            db.execute("""INSERT INTO hourly_counts
                (hour_local, entered, exited, frames, latency_sum_ms, latency_samples)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(hour_local) DO UPDATE SET
                    entered=entered+excluded.entered,
                    exited=exited+excluded.exited,
                    frames=frames+excluded.frames,
                    latency_sum_ms=latency_sum_ms+excluded.latency_sum_ms,
                    latency_samples=latency_samples+excluded.latency_samples""",
                       (self._hour(), entered, exited, frames, latency_sum_ms, latency_samples))

    def totals(self) -> tuple[int, int, int]:
        with sqlite3.connect(self.filename) as db:
            row = db.execute("SELECT COALESCE(SUM(entered),0), COALESCE(SUM(exited),0), "
                             "COALESCE(SUM(frames),0) FROM hourly_counts").fetchone()
        return int(row[0]), int(row[1]), int(row[2])

    def history(self) -> list[dict]:
        cutoff = (datetime.now().astimezone() - timedelta(hours=24)).strftime("%Y-%m-%d %H:00")
        with sqlite3.connect(self.filename) as db:
            rows = db.execute("SELECT hour_local, entered, exited FROM hourly_counts "
                              "WHERE hour_local >= ? ORDER BY hour_local DESC LIMIT 24",
                              (cutoff,)).fetchall()
        return [{"hour": row[0], "in": row[1], "out": row[2]} for row in reversed(rows)]


class RuntimeState:
    def __init__(self, db: AggregateDB, model_name: str) -> None:
        self.db = db
        self.lock = threading.Lock()
        self.entered, self.exited, _ = db.totals()
        self.session_frames = 0
        self.status = "starting"
        self.model_name = model_name
        self.started = time.monotonic()
        self.last_frame_at: float | None = None
        self.latencies = deque(maxlen=300)
        self.pending_in = 0
        self.pending_out = 0
        self.pending_frames = 0
        self.pending_latency_sum = 0.0
        self.pending_latency_samples = 0

    def record(self, events: list[str], inference_ms: float) -> None:
        with self.lock:
            entered = events.count("in")
            exited = events.count("out")
            self.entered += entered
            self.exited += exited
            self.session_frames += 1
            self.pending_in += entered
            self.pending_out += exited
            self.pending_frames += 1
            self.pending_latency_sum += inference_ms
            self.pending_latency_samples += 1
            self.latencies.append(inference_ms)
            self.last_frame_at = time.monotonic()
            self.status = "running"

    def flush(self) -> None:
        with self.lock:
            batch = (self.pending_in, self.pending_out, self.pending_frames,
                     self.pending_latency_sum, self.pending_latency_samples)
            if not any(batch):
                return
            self.pending_in = self.pending_out = self.pending_frames = 0
            self.pending_latency_sum = 0.0
            self.pending_latency_samples = 0
        try:
            self.db.add(*batch)
        except sqlite3.Error:
            with self.lock:
                self.pending_in += batch[0]
                self.pending_out += batch[1]
                self.pending_frames += batch[2]
                self.pending_latency_sum += batch[3]
                self.pending_latency_samples += batch[4]

    def snapshot(self) -> dict:
        with self.lock:
            latencies = list(self.latencies)
            status = self.status
            entered, exited, frames = self.entered, self.exited, self.session_frames
            started = self.started
            last_frame_at = self.last_frame_at
            model_name = self.model_name
        elapsed = max(0.001, time.monotonic() - started)
        stale = last_frame_at is None or time.monotonic() - last_frame_at > 5
        if status == "running" and stale:
            status = "camera_error"
        return {
            "status": status,
            "model": model_name,
            "counts": {"in": entered, "out": exited, "inside_estimate": max(0, entered - exited)},
            "runtime": {"frames": frames, "fps_average": round(frames / elapsed, 2)},
            "latency_inference_ms": latency_summary(latencies),
            "history_24h": self.db.history(),
            "privacy": {
                "processing": "on_device",
                "raw_frames_saved": False,
                "raw_frames_served": False,
                "biometric_identification": False,
                "track_ids_persisted": False,
                "persisted_data": "hourly aggregate counts and latency samples only",
            },
        }


def parse_source(value: str):
    if value.isdigit():
        return int(value)
    return value


def run_capture(source: str, model, state: RuntimeState, axis: str,
                line_ratio: float, line_deadband: float,
                confidence: float, device: str | None) -> None:
    import cv2

    parsed = parse_source(source)
    if isinstance(parsed, str) and "!" in parsed:
        capture = cv2.VideoCapture(parsed, cv2.CAP_GSTREAMER)
    else:
        capture = cv2.VideoCapture(parsed)
    if not capture.isOpened():
        with state.lock:
            state.status = "camera_error"
        return

    counter = CrossingCounter(axis=axis, line_ratio=line_ratio,
                              line_deadband=line_deadband)
    last_flush = time.monotonic()
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                with state.lock:
                    state.status = "camera_error"
                break
            started = time.perf_counter()
            prediction_options = {"conf": confidence, "classes": [0], "verbose": False}
            if device:
                prediction_options["device"] = device
            result = model.predict(frame, **prediction_options)[0]
            boxes = []
            if result.boxes is not None and len(result.boxes):
                boxes = result.boxes.xyxy.cpu().tolist()
            # CPU materialization synchronizes asynchronous accelerator work.
            inference_ms = (time.perf_counter() - started) * 1000.0
            height, width = frame.shape[:2]
            events = counter.update(boxes, width, height)
            state.record(events, inference_ms)
            # Release references promptly; the frame is never written, encoded, or served.
            del result, boxes, frame
            now = time.monotonic()
            if now - last_flush >= 5.0:
                state.flush()
                last_flush = now
    finally:
        capture.release()
        state.flush()


def create_app(state: RuntimeState) -> Flask:
    app = Flask(__name__, static_folder=None)

    @app.get("/")
    def dashboard():
        return send_from_directory(str(BASE_DIR / "dashboard"), "index.html")

    @app.get("/static/<path:filename>")
    def static_file(filename):
        return send_from_directory(str(BASE_DIR / "dashboard"), filename)

    @app.get("/api/stats")
    def stats():
        return jsonify(state.snapshot())

    @app.get("/health")
    def health():
        snapshot = state.snapshot()
        return jsonify({"status": snapshot["status"]}), (200 if snapshot["status"] == "running" else 503)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local-only StoreSense edge counter")
    parser.add_argument("--model", required=True, help="Local YOLO weights or TensorRT .engine path")
    parser.add_argument("--source", default="0", help="Camera index, /dev/video path, RTSP URI, or GStreamer pipeline")
    parser.add_argument("--db", default="./storesense-aggregates.sqlite3", help="SQLite file for aggregate-only data")
    parser.add_argument("--host", default="127.0.0.1", help="Keep loopback unless using a trusted private LAN")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--line-axis", choices=["x", "y"], default="x", help="x=vertical line; y=horizontal line")
    parser.add_argument("--line-ratio", type=float, default=0.5, help="Position along frame (0..1)")
    parser.add_argument("--line-deadband", type=float, default=0.02,
                        help="Hysteresis band width as a fraction of frame extent")
    parser.add_argument("--confidence", type=float, default=0.35)
    parser.add_argument("--device", default=None, help="Ultralytics device, for example 0 or cpu")
    args = parser.parse_args()

    if not 0.0 < args.line_ratio < 1.0:
        parser.error("--line-ratio must be between 0 and 1")
    if not 0.0 <= args.line_deadband < 0.5:
        parser.error("--line-deadband must be between 0 (inclusive) and 0.5")

    from ultralytics import YOLO

    model_path = Path(args.model)
    if not model_path.exists():
        parser.error(f"model file not found: {model_path}")
    model = YOLO(str(model_path), task="detect")
    db = AggregateDB(args.db)
    state = RuntimeState(db, model_path.name)
    worker = threading.Thread(
        target=run_capture,
        args=(args.source, model, state, args.line_axis, args.line_ratio,
              args.line_deadband, args.confidence, args.device),
        daemon=True,
        name="storesense-camera",
    )
    worker.start()
    app = create_app(state)
    try:
        app.run(host=args.host, port=args.port, debug=False, threaded=True, use_reloader=False)
    finally:
        state.flush()


if __name__ == "__main__":
    main()
