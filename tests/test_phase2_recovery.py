"""Offline checks of IK handovers. Use a real prefix and the independent PCB judge."""

from copy import copy
import unittest

import numpy as np

from telepix.control import PlanError
from telepix.phase2.bench import SOLAR, make_bench
from telepix.phase2.recorder import signature
from telepix.phase2.recovery import correction
from telepix.phase2.runner import LIMIT_MS, Simulation, script


def prefix(ms, offset=(0, 0), y_bias=.5):
    model = make_bench(SOLAR, offset, meshes=False, rail_height=-3)
    sim = Simulation(model, log=False)
    for _, cmd in script(model, offset, (0, y_bias)):
        sim.advance(cmd)
        if sim.ms == ms:
            return sim
    raise AssertionError(f"missing handover time {ms}")


def plan(sim, kind):
    return correction(sim.model, sim.data, sim.limiter.applied, sim.limiter.velocity, kind)


class RecoveryTest(unittest.TestCase):
    def run_correction(self, sim, kind):
        state = signature(sim.data)
        prev = sim.limiter.applied.copy()
        vel = sim.limiter.velocity.copy()
        start_ms = sim.ms
        events = sim.judge.events_ms.copy()
        suffix = list(plan(sim, kind))
        self.assertEqual(signature(sim.data), state)
        np.testing.assert_array_equal(sim.limiter.applied, prev)
        np.testing.assert_array_equal(sim.limiter.velocity, vel)
        self.assertLessEqual(start_ms + len(suffix) * 50, LIMIT_MS)
        self.assertEqual(suffix[0][0], "approach" if kind == "pregrasp" else "transfer")
        self.assertEqual(suffix[-1][0], "verify")
        for _, target in suffix:
            if sim.done:
                break
            # Exercise the command precision used after dataset conversion.
            sim.advance(target.astype(np.float32))
        result = sim.finish()
        self.assertTrue(result["success"], result)
        self.assertLessEqual(result["max_verify_error_mm"], SOLAR.tolerance)
        self.assertEqual(result["limiter"]["limited"], 0)
        for label, at in events.items():
            self.assertEqual(result["events_ms"][label], at)
        return result

    def test_pregrasp_and_motion_braking(self):
        for ms, offset, bias in ((2300, (0, 0), .5), (2900, (10, -10), -.5)):
            with self.subTest(ms=ms):
                sim = prefix(ms, offset, bias)
                if ms == 2900:
                    self.assertGreater(np.max(abs(sim.limiter.velocity)), .1)
                self.run_correction(sim, "pregrasp")

    def test_loaded_correction_preserves_grasp_and_rejects_release(self):
        sim = prefix(8900, (-10, 10), -.5)
        self.assertIn("hold", sim.judge.events_ms)
        with self.assertRaises(PlanError):
            plan(sim, "pregrasp")
        result = self.run_correction(sim, "held")
        self.assertLess(result["events_ms"]["grasp"], 8900)
        with self.assertRaises(PlanError):
            plan(sim, "held")

    def test_ineligible_states_and_elapsed_time(self):
        sim = prefix(2300)
        with self.assertRaises(PlanError):
            plan(sim, "held")
        with self.assertRaises(PlanError):
            plan(sim, "other")
        with self.assertRaises(PlanError):
            correction(sim.model, sim.data, sim.limiter.applied, [np.nan] * 6, "pregrasp")
        late = copy(sim.data)
        late.time = LIMIT_MS / 1000 - 1
        with self.assertRaisesRegex(PlanError, "insufficient remaining time"):
            correction(sim.model, late, sim.limiter.applied, sim.limiter.velocity, "pregrasp")


if __name__ == "__main__":
    unittest.main()
