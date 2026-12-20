"""Offline command audit contracts for the frozen ACT temporal ensemble evaluation."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tools import phase2_exp4_eval as ev


class TemporalAudit(unittest.TestCase):
    def test_pair_finishes_mid_chunk(self):
        chunks = np.arange(3 * 20 * 7, dtype=float).reshape(3, 20, 7)
        result = ev.expected_requests(chunks, 10, 4, "gripper_pair")
        raw = ev.expected_requests(chunks, 10, 4, "none")
        np.testing.assert_array_equal(result[:4], chunks[0, :4])
        np.testing.assert_array_equal(result[:, :6], raw[:, :6])
        np.testing.assert_array_equal(result[8:, 6], 0.5 * (chunks[1, 4:6, 6] + chunks[2, :2, 6]))

    def test_exp_uses_only_current_and_overlapping_past_chunks(self):
        chunks = np.zeros((24, 20, 7))
        chunks[0] = 100  # Only present through tick 19.
        chunks[1, 19] = 1  # Oldest contributor to tick 20.
        chunks[20, 0] = 2  # Newest contributor to tick 20.
        chunks[21] = 1000  # Future query.
        score = (1 + 2 * np.exp(-.19)) / sum(np.exp(-.01 * np.arange(20)))
        full = ev.expected_requests(chunks, 24, 1, "all_exp")
        jaw = ev.expected_requests(chunks, 24, 1, "gripper_exp")
        np.testing.assert_allclose(full[20], np.full(7, score))
        np.testing.assert_allclose(jaw[20], [2.] * 6 + [score])
        np.testing.assert_array_equal(full[0], chunks[0, 0])

    def test_unknown_mode_and_nonfinite_forecasts_fail(self):
        chunks = np.zeros((1, 20, 7))
        for args in ((4, "all_exp"), (1, "gripper_pair"), (2, "none")):
            with self.assertRaises(ValueError):
                ev.expected_requests(chunks, 1, *args)
        chunks[0, 19] = np.nan
        with self.assertRaises(ValueError):
            ev.expected_requests(chunks, 1, 1, "none")

    def test_reject_stale_image_clock_and_uncombined_commands(self):
        # Query at 300 and 500 ms with termination during the first tick after re-query.
        end = 521
        ms = np.r_[np.arange(0, end, 50), end]
        chunks = np.zeros((2, 20, 7))
        chunks[0, 4, 6] = .02
        raw = np.vstack((np.tile(np.r_[ev.HOME, 0.], (6, 1)), chunks[0, :4], chunks[1, :1]))
        request = raw.copy()
        request[-1, 6] = .01
        metadata = dict(elapsed_ms=end, policy=dict(execute=4, ensemble="gripper_pair"))
        trace = dict(ms=ms, executed_ms=np.diff(ms), query_ms=np.array([300, 500]),
                     rgb_ms=np.array([300, 500]), telemetry_columns=ev.TELEMETRY,
                     telemetry=np.arange(1, end+1)[:, None], phase=np.array(["home"]*6 + ["policy"]*5),
                     action=request.copy(), limited=np.zeros_like(request, dtype=bool),
                     chunk=chunks, request=request)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for camera in ev.CAMS:
                np.save(folder / (camera + ".npy"), np.zeros((2, *ev.SHAPE), dtype=np.uint8))
            ev.audit(metadata, trace, folder)
            with self.assertRaisesRegex(ValueError, "clock"):
                ev.audit(metadata, dict(trace, rgb_ms=np.array([300, 300])), folder)
            with self.assertRaises(AssertionError):
                ev.audit(metadata, dict(trace, request=raw), folder)


if __name__ == "__main__":
    unittest.main()
