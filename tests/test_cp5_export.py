"""CP5 handover integrity and LeRobot v3 round-trip tests. Run in .venv-act."""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

if find_spec("torch") is None or find_spec("lerobot") is None:
    raise unittest.SkipTest("CP5 export tests use .venv-act")

import numpy as np
import torch

from telepix.cp3_raw import digest, write_json
from telepix.phase2 import cp5_export as cp, placements


class ExportTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.bank = self.root / "train"
        placements.prepare(self.bank)
        self.parents = self.root / "raw"
        self.rows = placements.load(self.bank)
        self.info = dict(stats={k: dict(mean=[.2]*7, std=[.03]*7) for k in (cp.STATE, "action")},
                         floor=1e-6, split_sha256=digest(self.bank / "splits/train.json"))
        self.source = dict(checkpoint=cp.SHA, stats=self.info["stats"], placements={})
        self.model = self.root / "fake.pt"
        self.model.write_bytes(b"fixture")
        self.source["checkpoint"] = digest(self.model)
        self.enterContext(patch.multiple(cp, EXPERT=self.bank, PARENTS=self.parents,
                                         MODEL=self.model, SHA=digest(self.model)))
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def record(self, index, n, name=None, shifted=False, clipped=False, delta=0):
        placement = self.rows[index]
        p = placement["placement_id"]
        parent = "act_" + p
        name = name or f"b{index}"
        r = dict(placement, files_version={}, mujoco="test", case={}, rail_mm=-3, limit_ms=18000,
                 physics_hz=1000, fps=20)
        q = 300
        for branch in (False, True):
            folder = self.root / "branches" / name if branch else self.parents / parent
            folder.mkdir(parents=True, exist_ok=True)
            trial = dict(r, id=folder.name, kind="cp5" if branch else "policy", success=branch,
                         elapsed_ms=q+n*50, parent_id=parent, branch_ms=q, warmup_steps=0,
                         branch_kind="A", intervention_role="recovery", correction_steps=min(n, 4), max_verify_error_mm=.03,
                         policy=dict(checkpoint=cp.SHA, stats=self.info["stats"]), strict_ms=1000)
            if branch:
                trial["parent_sha256"] = digest(self.parents / parent / "audit.json")
            write_json(folder / "trial.json", trial)
            ms = np.arange(n+1)*50+q
            state = .001*np.tile(np.arange(n+1)[:, None], (1, 7))
            state[:, -1] = .08
            action = state[1:] + index*.1
            sig = ms.astype(str)
            np.savez(folder / "trace.npz", state=state, action=action, time=ms/1000, ms=ms,
                     rgb_ms=ms[:-1], query_ms=ms[:-1], qpos=state, qvel=state, executed_ms=np.diff(ms),
                     velocity=state, prev_target=state, signature=sig, request=action, limited=[clipped])
            rgb = np.zeros((n, 240, 320, 3), dtype=np.uint8)
            rgb[:, 0, 0, 0] = np.arange(n)+(8*int(shifted)+delta)*int(branch)
            np.save(folder / "external.npy", rgb)
            np.save(folder / "wrist.npy", 255-rgb)
            write_json(folder / "audit.json", dict(success=branch, files={
                f.name: digest(f) for f in folder.iterdir() if f.name != "audit.json"}))
        self.source["placements"][p] = dict(placement, parent_id=parent,
                                            parent_sha256=digest(self.parents / parent / "audit.json"))
        write_json(self.root / "source.json", self.source)
        return name

    def write(self, names):
        path = self.root / "lerobot"
        rows = cp.selection(self.root, names, self.info)
        cp._write(self.root, path, rows, self.info)
        data, checks = cp._readback(self.root, path, rows, self.info)
        report = path / "verification.json"
        write_json(report, dict(checks, passed=True, files=cp.file_hashes(path), smoke=dict(passed=True),
                               optimizer_steps=0, checkpoint_sha256=cp.SHA,
                               source_sha256=digest(self.root / "source.json")))
        replay = [dict(id=r["id"], native_sha256=r["source"], parent_id=r["parent_id"], success=True,
                       replay_passed=True, limited_before=5, limited_after=5, strict_ms=1020,
                       max_verify_error_mm=.015, readback_sha256=checks["readback_sha256"][r["id"]+".npy"])
                  for r in rows]
        write_json(self.root / "lerobot_replay.json", dict(episodes=replay, verification_sha256=digest(report)))
        obs = self.root / "diagnostics/observe/results.json"
        physical = self.root / "physical.jsonl"
        physical.write_text("".join(json.dumps(row)+"\n" for row in rows))
        decisions = {r["id"]: dict(passed=True, role="recovery", placement_id=r["placement_id"],
                                   branch_ms=r["branch_ms"]) for r in rows}
        write_json(obs, dict(branches=decisions, checkpoint_sha256=cp.SHA, optimizer_steps=0,
                             physical_sha256=digest(physical)))
        manifest = [dict(id=name, verification_sha256=digest(report), replay_passed=True, observe_sha256=digest(obs),
                         readback_sha256=checks["readback_sha256"][name + ".npy"]) for name in names]
        return data, manifest

    def approve(self, items):
        (self.root / "approved.jsonl").write_text("".join(json.dumps(a)+"\n" for a in items))
        return cp.approved_dataset(self.root)

    def test_short_episodes_masks_and_approved_view(self):
        ns = (1, 19, 20, 21)
        names = [self.record(i, n) for i, n in enumerate(ns)]
        data, records = self.write(names)
        self.assertEqual(data.lengths, list(ns))
        self.assertEqual(data.info["stats"], self.info["stats"])
        self.assertNotEqual(data.info["diagnostic_stats"], data.info["stats"])
        selected = self.approve([records[-1], records[0]])
        self.assertEqual(selected.lengths, [4, 1])
        self.assertEqual(len(selected), 5)
        torch.testing.assert_close(selected[0]["action"], data[40]["action"])
        self.assertEqual(selected[0]["action_is_pad"].sum(), 0)
        self.assertEqual(selected[4]["action_is_pad"].sum(), 19)
        self.assertEqual(set(selected[0]), {*cp.RGB, cp.STATE, "action", "action_is_pad"})
        with self.assertRaisesRegex(ValueError, "No approved"):
            self.approve([])
        with self.assertRaisesRegex(ValueError, "missing physical"):
            self.approve([dict(records[0], replay_passed=False)])
        with self.assertRaisesRegex(ValueError, "Observation gate"):
            self.approve([dict(records[0], observe_sha256="wrong")])
        replay = self.root / "lerobot_replay.json"
        proof = cp.read_json(replay)
        proof["episodes"][0]["limited_after"] += 1
        write_json(replay, proof)
        with self.assertRaisesRegex(ValueError, "missing physical"):
            self.approve([records[0]])
        (self.root / "lerobot/readback/b0.npy").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "changed exported"):
            self.approve(records)

    def test_duplicate_parent_is_never_admitted(self):
        _, records = self.write([self.record(0, 2), self.record(0, 2, "other")])
        with self.assertRaisesRegex(ValueError, "Repeated parent"):
            self.approve(records)

    def test_rerender_rounding_and_lossless_readback(self):
        name = self.record(0, 3, delta=1)
        data, _ = self.write([name])
        self.assertEqual(data.info["episodes"][0]["rgb_max_delta"], {"external": 1, "wrist": 1})
        self.assertEqual(data[0][cp.RGB[0]][0, 0, 0], 1/255)
        self.record(0, 3, delta=2)
        with self.assertRaisesRegex(ValueError, "handover image"):
            cp.selection(self.root, [name], self.info)

    def test_reject_shift_clip_foreign_xy_and_wrong_parent(self):
        name = self.record(0, 1, shifted=True)
        with self.assertRaisesRegex(ValueError, "handover image"):
            cp.selection(self.root, [name], self.info)
        self.record(0, 1, clipped=True)
        with self.assertRaisesRegex(ValueError, "Clipped correction"):
            cp.selection(self.root, [name], self.info)
        self.record(0, 1)
        self.source["placements"][self.rows[0]["placement_id"]]["parent_sha256"] = "bad"
        write_json(self.root / "source.json", self.source)
        with self.assertRaisesRegex(ValueError, "Wrong parent SHA"):
            cp.selection(self.root, [name], self.info)
        self.rows[0]["xy_um"] = [234, 567]
        self.record(0, 1)
        with self.assertRaisesRegex(ValueError, "Invalid correction"):
            cp.selection(self.root, [name], self.info)

