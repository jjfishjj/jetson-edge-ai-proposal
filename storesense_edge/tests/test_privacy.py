import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from server import AggregateDB, RuntimeState, create_app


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


if __name__ == "__main__":
    unittest.main()
