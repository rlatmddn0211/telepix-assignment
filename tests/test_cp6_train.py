"""Regression checks for the paired step schedule and rolling restart files."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from importlib.util import find_spec

import numpy as np


@unittest.skipUnless(find_spec("lerobot"), "requires .venv-act")
class CP6TrainTest(unittest.TestCase):
    def test_shuffle(self):
        import torch
        from telepix.phase2.cp6_data import normal_plan
        g = torch.Generator().manual_seed(5678)
        p, states = normal_plan(13200, g.get_state())
        self.assertEqual(p.shape, (100000, 16))
        for i in range(122):
            self.assertTrue(torch.equal(states[i], g.get_state()))
            block = p[i*825:(i+1)*825]
            expected = torch.randperm(13200, generator=g).numpy().reshape(-1, 16)
            np.testing.assert_array_equal(block, expected[:len(block)])
        self.assertTrue(torch.equal(states[-1], g.get_state()))
        self.assertEqual(len(block), 175)

    def test_resume(self):
        from telepix.phase2.cp6_train import save, load_state, CHECKPOINT, TRAIN
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            for step in (204000, 205000, 206000, 207000):
                cfg = dict(format="oresat-act-cp6-v1", arm="base", parent_sha256=CHECKPOINT)
                adam = dict(state={0: dict(step=step)}, param_groups=[dict(lr=1e-5)])
                state = dict(updates=step, config=cfg, info=dict(split_sha256=TRAIN), optimizer=adam)
                save(run, state, dict(arm="base", global_step=step, loss=.05))
                path = run / f"step_{step}.pt"
                self.assertEqual(load_state(path), state)
            self.assertEqual(sorted(p.stem for p in run.glob("*.pt")), ["step_205000", "step_207000"])
            path.write_bytes(b"incomplete")
            with self.assertRaisesRegex(ValueError, "Damaged"):
                load_state(path)

    @unittest.skipUnless(Path("outputs/phase2/cp6/dual100k/verified.json").is_file(), "local data")
    def test_equal_padding(self):
        from telepix.phase2.cp6_data import MODEL, matched_data, mix, normal_plan, checkpoint
        saved = checkpoint(MODEL)
        data, anchors = matched_data(saved["info"])
        p, _ = normal_plan(13200, saved["rng"]["shuffle"])
        m = mix(p, anchors, data, saved["info"])
        selected = m >= 13200
        self.assertEqual(selected.sum(), 80000)
        self.assertTrue((p[selected] % 264 <= 244).all())
        np.testing.assert_array_equal(p[~selected], m[~selected])
        np.testing.assert_array_equal(p[0], m[0])
        self.assertEqual(len(set(m[selected])), 1632)
