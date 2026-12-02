"""CPU-only publication clocks: optional metrics never add device operations."""

import unittest
from unittest.mock import patch

from sglang.srt.weight_sync.profiling import weight_load_stage
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestPublicationProfiling(unittest.TestCase):
    def test_disabled_observation_does_not_even_read_the_clock(self):
        with (
            patch("sglang.srt.weight_sync.profiling.perf_counter") as clock,
            weight_load_stage(None, "tensor_model_load"),
        ):
            pass
        clock.assert_not_called()

    def test_observation_preserves_loader_failure_and_records_elapsed_wall_time(self):
        events = []
        with (
            patch("sglang.srt.weight_sync.profiling.perf_counter", side_effect=[2.0, 5.0]),
            self.assertRaisesRegex(RuntimeError, "load failed"),
            weight_load_stage(
                lambda elapsed, stage: events.append((elapsed, stage)),
                "tensor_model_load",
            ),
        ):
            raise RuntimeError("load failed")
        self.assertEqual(events, [(3.0, "tensor_model_load")])

