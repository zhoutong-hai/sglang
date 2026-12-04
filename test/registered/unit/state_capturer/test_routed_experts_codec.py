"""CPU coverage of the paired R3 wire format, including K3's 896 experts."""

import unittest

import numpy as np
import pybase64
from sglang.srt.state_capturer.routed_experts_codec import (
    BASE64_INT32,
    ZSTD,
    RoutedExpertsEncoder,
    decode_routed_experts,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestRoutedExpertsCodec(unittest.TestCase):
    def test_roundtrip_preserves_every_id_and_dtype(self):
        rng = np.random.default_rng(42)
        for experts, dtype in ((128, np.uint8), (896, np.int16), (40000, np.int32)):
            with self.subTest(experts=experts):
                rows = np.sort(rng.integers(0, experts, (17, 93, 8)), axis=-1).astype(
                    dtype
                )
                rows[0, 0, -1] = experts - 1
                encoded = RoutedExpertsEncoder(ZSTD).encode(rows)
                decoded = decode_routed_experts(encoded)
                self.assertEqual(decoded.dtype, rows.dtype)
                self.assertTrue(decoded.flags.c_contiguous)
                np.testing.assert_array_equal(decoded, rows)
                # The IPC numpy path must preserve the legacy wire layout too.
                legacy = RoutedExpertsEncoder(BASE64_INT32).encode(rows)
                raw = np.frombuffer(pybase64.b64decode(legacy), dtype=np.int32)
                np.testing.assert_array_equal(raw.reshape(rows.shape), rows)

    def test_large_strided_k3_rows_use_threaded_compression(self):
        rows = np.full((4096, 93, 8), 895, dtype=np.int16)[::2]
        encoder = RoutedExpertsEncoder(ZSTD)
        np.testing.assert_array_equal(decode_routed_experts(encoder.encode(rows)), rows)
        # Reuse the same encoder for the next request and an empty request.
        np.testing.assert_array_equal(
            decode_routed_experts(encoder.encode(rows[:2])), rows[:2]
        )
        empty = rows[:0]
        np.testing.assert_array_equal(
            decode_routed_experts(encoder.encode(empty)), empty
        )

    def test_malformed_frames_are_rejected(self):
        rows = np.full((17, 93, 8), 895, dtype=np.int16)
        data = bytearray(pybase64.b64decode(RoutedExpertsEncoder(ZSTD).encode(rows)))
        cases = [data[:8], data[:-1], data + b"extra"]
        for offset, value in ((0, 0), (4, 255), (5, ord("?")), (8, 1)):
            changed = data.copy()
            changed[offset] = value
            cases.append(changed)
        for malformed in cases:
            with (
                self.subTest(payload=bytes(malformed[:16])),
                self.assertRaises(ValueError),
            ):
                decode_routed_experts(pybase64.b64encode(malformed).decode("ascii"))


if __name__ == "__main__":
    unittest.main()
