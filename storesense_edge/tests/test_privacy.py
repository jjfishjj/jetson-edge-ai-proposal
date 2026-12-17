import json
import sqlite3
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from server import AggregateDB, RuntimeState, create_app, run_capture


class PrivacyContractTests(unittest.TestCase):
    def test_stats_api_exposes_aggregates_only_and_no_video_route(self):
        with tempfile.TemporaryDirectory() as tmp:
            filename = str(Path(tmp) / "stats.sqlite3")
            db = AggregateDB(filename)
            state = RuntimeState(db, "unit-test-model")
            state.record(["in"], 12.5)
            state.flush()
            client = create_app(state).test_client()

            response = client.get("/api/stats")
            self.assertEqual(response.status_code, 200)
            payload = response.get_json()
            self.assertEqual(payload["counts"]["in"], 1)
            self.assertEqual(payload["privacy"]["raw_frames_saved"], False)
            self.assertEqual(payload["privacy"]["raw_frames_served"], False)
            self.assertEqual(payload["privacy"]["track_ids_persisted"], False)
            self.assertNotIn("image", json.dumps(payload).lower())
            self.assertEqual(client.get("/video").status_code, 404)
            self.assertEqual(client.get("/stream").status_code, 404)

            with sqlite3.connect(filename) as connection:
                columns = {row[1] for row in connection.execute("PRAGMA table_info(hourly_counts)")}
            self.assertEqual(columns, {
                "hour_local", "entered", "exited", "frames", "latency_sum_ms", "latency_samples"
            })

    def test_capture_uses_configured_deadband(self):
        class Frame:
            shape = (100, 100, 3)

            def __init__(self, center_x):
                self.center_x = center_x

        class Capture:
            def __init__(self):
                self.centers = iter((40, 49, 51, 49, 60))

            def isOpened(self):
                return True

            def read(self):
                try:
                    return True, Frame(next(self.centers))
                except StopIteration:
                    return False, None

            def release(self):
                pass

        class Boxes:
            def __init__(self, values):
                self.values = values
                self.xyxy = types.SimpleNamespace(
                    cpu=lambda: types.SimpleNamespace(tolist=lambda: self.values)
                )

            def __len__(self):
                return len(self.values)

        class Model:
            def predict(self, frame, **options):
                x = frame.center_x
                return [types.SimpleNamespace(boxes=Boxes([[x - 5, 10, x + 5, 30]]))]

        with tempfile.TemporaryDirectory() as tmp:
            state = RuntimeState(AggregateDB(str(Path(tmp) / "counts.sqlite3")), "test-model")
            capture = Capture()
            cv2 = types.SimpleNamespace(VideoCapture=lambda source: capture)
            with patch.dict("sys.modules", {"cv2": cv2}):
                run_capture("fake", Model(), state, "x", 0.5, 0.04, 0.35, None)

            self.assertEqual(state.snapshot()["counts"]["in"], 1)
            self.assertEqual(state.snapshot()["counts"]["out"], 0)


if __name__ == "__main__":
    unittest.main()
