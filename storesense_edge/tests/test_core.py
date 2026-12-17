import unittest

from core import (CrossingCounter, evaluate_deadband_sweep,
                  evaluate_directional_counts, evaluate_frames, latency_summary)


class CrossingCounterTests(unittest.TestCase):
    def test_counts_one_left_to_right_crossing(self):
        counter = CrossingCounter(axis="x", line_ratio=0.5, max_distance=100)
        self.assertEqual(counter.update([[10, 10, 30, 30]], 100, 100), [])
        self.assertEqual(counter.update([[45, 10, 65, 30]], 100, 100), ["in"])
        self.assertEqual(counter.update([[60, 10, 80, 30]], 100, 100), [])

    def test_counts_reverse_crossing_as_exit(self):
        counter = CrossingCounter(axis="x", line_ratio=0.5, max_distance=100)
        counter.update([[60, 10, 80, 30]], 100, 100)
        self.assertEqual(counter.update([[35, 10, 55, 30]], 100, 100), ["out"])

    def test_returns_only_anonymous_crossing_event(self):
        counter = CrossingCounter(max_distance=100)
        counter.update([[10, 10, 30, 30]], 100, 100)
        events = counter.update([[45, 10, 65, 30]], 100, 100)
        self.assertEqual(events, ["in"])
        self.assertTrue(all(event in {"in", "out"} for event in events))

    def test_deadband_suppresses_repeated_crossings_from_line_jitter(self):
        counter = CrossingCounter(axis="x", line_ratio=0.5, max_distance=100)
        box_at = lambda center_x: [center_x - 5, 10, center_x + 5, 30]
        self.assertEqual(counter.update([box_at(40)], 100, 100), [])
        for center_x in (49, 51, 49, 51):
            self.assertEqual(counter.update([box_at(center_x)], 100, 100), [])
        self.assertEqual(counter.update([box_at(52)], 100, 100), ["in"])
        for center_x in (51, 49, 51):
            self.assertEqual(counter.update([box_at(center_x)], 100, 100), [])
        self.assertEqual(counter.update([box_at(40)], 100, 100), ["out"])

    def test_counts_top_to_bottom_crossing_with_deadband(self):
        counter = CrossingCounter(axis="y", line_ratio=0.5, max_distance=100)
        self.assertEqual(counter.update([[10, 20, 30, 40]], 100, 100), [])
        self.assertEqual(counter.update([[10, 40, 30, 60]], 100, 100), [])
        self.assertEqual(counter.update([[10, 47, 30, 67]], 100, 100), ["in"])
        self.assertEqual(counter.update([[10, 32, 30, 52]], 100, 100), ["out"])

    def test_rejects_invalid_line_deadband(self):
        for deadband in (-0.01, 0.5):
            with self.subTest(deadband=deadband), self.assertRaises(ValueError):
                CrossingCounter(line_deadband=deadband)


class MetricsTests(unittest.TestCase):
    def test_detection_and_count_metrics(self):
        gt = [{"frame": 0, "boxes": [[0, 0, 10, 10], [20, 20, 30, 30]]}]
        pred = [{"frame": 0, "boxes": [[0, 0, 10, 10], [25, 25, 35, 35], [40, 40, 50, 50]]}]
        result = evaluate_frames(gt, pred, iou_threshold=0.5)
        self.assertEqual(result["true_positives"], 1)
        self.assertEqual(result["false_positives"], 2)
        self.assertEqual(result["false_negatives"], 1)
        self.assertEqual(result["count_mae_people_per_frame"], 1.0)

    def test_sparse_ground_truth_ignores_unlabeled_predictions(self):
        gt = [{"frame": 4, "boxes": [[0, 0, 10, 10]]}]
        pred = [{"frame": 3, "boxes": [[0, 0, 10, 10]]},
                {"frame": 4, "boxes": [[0, 0, 10, 10]]}]
        result = evaluate_frames(gt, pred)
        self.assertEqual(result["frames_evaluated"], 1)
        self.assertEqual(result["true_positives"], 1)

    def test_directional_count_errors(self):
        result = evaluate_directional_counts({"in": 11, "out": 9}, {"in": 10, "out": 9})
        self.assertEqual(result["directional_count_mae_people"], 0.5)
        self.assertFalse(result["exact_both_directions"])

    def test_latency_percentiles(self):
        result = latency_summary([1, 2, 3, 4, 100])
        self.assertEqual(result["p50_ms"], 3.0)
        self.assertEqual(result["p95_ms"], 100.0)


class DeadbandSweepTests(unittest.TestCase):
    def test_sweep_replays_same_detections_and_scores_manual_counts(self):
        box_at = lambda center_x: [center_x - 5, 10, center_x + 5, 30]
        detections = [([box_at(x)], 100, 100) for x in (40, 49, 51, 49, 60)]

        results = evaluate_deadband_sweep(
            detections, [0.04, 0.0, 0.04], expected_counts={"in": 1, "out": 0}
        )

        self.assertEqual([row["line_deadband"] for row in results], [0.0, 0.04])
        self.assertEqual(results[0]["directional_counts_predicted"], {"in": 2, "out": 1})
        self.assertEqual(results[1]["directional_counts_predicted"], {"in": 1, "out": 0})
        self.assertEqual(results[1]["directional_count_evaluation"]["directional_count_mae_people"], 0.0)

    def test_sweep_requires_valid_candidates(self):
        with self.assertRaises(ValueError):
            evaluate_deadband_sweep([], [])
        with self.assertRaises(ValueError):
            evaluate_deadband_sweep([], [0.5])


if __name__ == "__main__":
    unittest.main()
