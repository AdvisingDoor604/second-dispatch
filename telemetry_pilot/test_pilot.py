import unittest

from pilot import analyze, example_trace


class PilotTests(unittest.TestCase):
    def test_clock_offset_can_flip_the_unchecked_decision(self):
        result = analyze(example_trace())
        self.assertGreater(result["unchecked_rate"], result["required_rate"])
        self.assertLess(result["rate_interval"][1], result["required_rate"])
        self.assertEqual(result["verdict"], "below_required_rate")
        self.assertLessEqual(result["rate_interval"][0], 0.24)
        self.assertGreaterEqual(result["rate_interval"][1], 0.24)

    def test_rate_with_margin_clears_the_screen(self):
        result = analyze(example_trace(cap_rate=0.30))
        self.assertEqual(result["verdict"], "meets_required_rate")

    def test_close_rate_remains_inconclusive(self):
        result = analyze(example_trace(cap_rate=0.25))
        self.assertEqual(result["verdict"], "inconclusive")

    def test_unbounded_clock_and_sparse_progress_produce_no_rate_bound(self):
        for packet in [example_trace(clock_uncertainty_s=None), example_trace(cadence_s=120)]:
            with self.subTest(packet=packet["progress_clock"]):
                result = analyze(packet)
                self.assertEqual(result["verdict"], "insufficient_evidence")
                self.assertIsNone(result["rate_interval"])

    def test_meter_gap_or_out_of_band_reading_produces_no_rate_bound(self):
        for invalid in [None, {"start_s": 270, "end_s": 300, "min_w": 199, "max_w": 742}]:
            packet = example_trace()
            if invalid is None:
                packet["power_intervals"].pop(9)
            else:
                packet["power_intervals"][9] = invalid
            with self.subTest(invalid=invalid):
                self.assertEqual(analyze(packet)["verdict"], "insufficient_evidence")

    def test_counter_reset_produces_no_rate_bound(self):
        packet = example_trace()
        packet["progress_samples"][11]["completed_work"] = 0
        self.assertEqual(analyze(packet)["verdict"], "insufficient_evidence")

    def test_counter_restart_is_visible_even_if_counter_never_decreases(self):
        packet = example_trace()
        for sample in packet["progress_samples"][10:]:
            sample["counter_epoch"] = "restarted-run"
        self.assertEqual(analyze(packet)["verdict"], "insufficient_evidence")

    def test_full_and_capped_power_bands_must_establish_distinct_states(self):
        packet = example_trace()
        packet["cap_window"]["band_w"] = [198, 742]
        with self.assertRaisesRegex(ValueError, "below the full-power band"):
            analyze(packet)

    def test_bounds_cover_ground_truth_with_jitter_inside_the_clock_bound(self):
        packet = example_trace()
        for index, sample in enumerate(packet["progress_samples"]):
            sample["time_s"] += 0.9 if index % 2 == 0 else -0.9
        low, high = analyze(packet)["rate_interval"]
        self.assertLessEqual(low, 0.24)
        self.assertGreaterEqual(high, 0.24)

    def test_no_progress_under_cap_produces_valid_zero_rate(self):
        result = analyze(example_trace(cap_rate=0.0))
        self.assertEqual(result["rate_interval"], [0.0, 0.0])
        self.assertEqual(result["verdict"], "below_required_rate")

    def test_timestamp_on_transition_is_not_used_for_aligned_rate(self):
        result = analyze(example_trace())
        self.assertEqual(result["cap_progress"]["time_s"], [270, 450])
        self.assertEqual(result["full_progress"]["time_s"], [30, 210])


if __name__ == "__main__":
    unittest.main()
