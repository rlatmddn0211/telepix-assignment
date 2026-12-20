"""CP5 source gates at control, policy and physics rates."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from telepix.phase2 import cp5_sources as cp


class SignalTests(unittest.TestCase):
    def setUp(self):
        z = np.zeros((3000, len(cp.TELEMETRY)))
        z[:, 0] = np.arange(1, 3001)
        z[:, 1] = 84
        z[:, 11] = 55
        z[:, 15] = .25
        self.z = z
        self.q = np.array([500, 700, 900])

    def test_sustained_signal_and_touch_history(self):
        self.assertEqual(cp.a_signals(self.z, self.q)["early"], [500, 700, 900])
        self.z[449, 1] = 85  # just one invalid 50 ms sample
        self.z[700, 16] = 1  # 701 ms, invisible at 700 ms
        self.assertEqual(cp.a_signals(self.z, self.q)["early"], [700])
        self.z[:, 9] = 3
        self.z[:, 11] = 45
        self.assertEqual(cp.a_signals(self.z, self.q)["clearance"], [500, 700])

    def test_stall_requires_hold_and_pcb_displacement(self):
        self.z[:, 9:11] = cp.TARGET  # hand at target with no board displacement
        q = np.arange(300, 3000, 200)
        self.assertFalse(cp.c_signals(self.z, q, {}))
        self.assertEqual(cp.c_signals(self.z, q, {"hold": 1101})[0], 2300)
        self.z[2299:, 12:14] = .1 * cp.TARGET
        self.assertFalse(cp.c_signals(self.z, q, {"hold": 1101}))
        self.z[2299:, 12:14] = -.03 * cp.TARGET
        self.assertAlmostEqual(cp.progress(self.z)[2299], -.03)
        self.assertEqual(cp.c_signals(self.z, q, {"hold": 1101})[0], 2700)

    def test_prevention_and_contact_roles_are_causal(self):
        z = self.z
        ev = dict(settled=300, touch=601, grasp=700, liftoff=801)
        prior = cp._window("A", 500, dict(early=[700]), z, ev, .001)
        self.assertTrue(prior["eligible"])
        self.assertEqual(prior["role"], "prevention")
        z[600:900, 16] = 1
        z[600:900, 2:4] = .7
        self.assertFalse(cp._window("A", 700, {}, z, ev, .001)["eligible"])
        self.assertEqual(cp._window("B", 700, {}, z, ev, .03)["role"], "prevention")
        z[800:, 15] = 0
        air = cp._window("B", 900, {}, z, ev, .03)
        self.assertTrue(air["eligible"])
        self.assertEqual(air["role"], "recovery")
        z[899, 2] = 0
        self.assertFalse(cp._window("B", 900, {}, z, ev, .03)["eligible"])

    def test_no_overwrite_on_repeat(self):
        with TemporaryDirectory() as path:
            root = Path(path)
            data = [dict(id="example")]
            old = cp._freeze_candidates(root, data)
            self.assertEqual(cp._freeze_candidates(root, data), old)
            with self.assertRaisesRegex(ValueError, "changed"):
                cp._freeze_candidates(root, [dict(id="altered")])
            self.assertEqual(cp._freeze_candidates(root, data), old)

    def test_chunk_tail_and_unused_predictions(self):
        chunk = np.arange(280).reshape(2, 20, 7).astype(float)
        trace = dict(chunk=chunk, query_ms=[300, 500],
                     request=np.vstack([np.zeros((6, 7)), chunk[0, :4], chunk[1, :1]]))
        cp.verify_chunks(trace)
        chunk[1, 1] += 100  # first unused prediction
        cp.verify_chunks(trace)
        chunk[1, 0] += 100
        with self.assertRaisesRegex(ValueError, "prediction"):
            cp.verify_chunks(trace)


@unittest.skipUnless((cp.ROOT / "source.json").exists(), "requires frozen CP5 audit")
class FrozenBankTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = {r["placement_id"]: r for r in cp._locked_rows(cp.ROOT)}

    def test_bank_summary_and_prevention_roles(self):
        source = cp.read(cp.ROOT / "source.json")
        counts = source["summary"]
        self.assertEqual(counts["partial_commands"], 19)
        self.assertEqual(counts["partial_chunks"], 46)
        self.assertEqual(counts["expert_A_signals"], 0)
        self.assertEqual(counts["expert_C_signals"], 0)
        self.assertEqual((counts["queries"], counts["requests"]), (3086, 12249))
        self.assertEqual(self.rows["train_23_01"]["times_ms"], [])
        self.assertEqual(self.rows["train_04_01"]["times_ms"], [6700, 6900, 7100])
        self.assertEqual([w["role"] for w in self.rows["train_23_00"]["windows"]],
                         ["recovery", "prevention"])

    def test_tiny_closure_and_native_prefix(self):
        row = self.rows["train_12_00"]
        _, trace = cp.recorder.load(cp.PARENTS / "raw" / row["parent_id"])
        early = trace["action"][13:16, 6]
        self.assertTrue(np.any((early > 1e-8) & (early < 1e-4)))
        sim = cp.restore_candidate(row, 2100)
        self.assertGreater(sim.limiter.limited, 0)
        self.assertEqual(sim.ms, 2100)
        self.assertEqual(cp.recorder.signature(sim.data), trace["signature"][42])

    def test_untrusted_parent_non_query_and_terminal(self):
        row = self.rows["train_15_00"]
        for change in (dict(parent_sha256="0"*64), dict(placement_id="val_15_00"),
                       dict(xy_um=[0, 0]), dict(kind="C")):
            with self.assertRaisesRegex(ValueError, "Unknown CP5"):
                cp.restore_candidate(dict(row, **change), 2900)
        for ms in [2950, row["elapsed_ms"]]:
            with self.assertRaisesRegex(ValueError, "Ineligible"):
                cp.restore_candidate(row, ms)
        with TemporaryDirectory() as path:
            f = Path(path) / "candidates.jsonl"
            f.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "Changed candidates"):
                cp.restore_candidate(row, 2900, f.parent)
