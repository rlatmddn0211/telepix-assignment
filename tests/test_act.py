"""CP3 ACT integration tests. Run separately with .venv-act/bin/python -m unittest discover -s tests -p test_act.py."""

from importlib.util import find_spec
import unittest

if find_spec("torch") is None or find_spec("lerobot") is None:
    raise unittest.SkipTest("The ACT tests use the separate .venv-act environment")

import torch
from telepix.act_smoke import CAMERAS, CHUNK, STATE, probe_batch, smoke


class Fixture:
    lengths = [272, 273]

    def __len__(self):
        return sum(self.lengths)

    def __getitem__(self, i):
        end = self.lengths[0] if i < self.lengths[0] else len(self)
        idx = torch.arange(i, i+CHUNK)
        image = torch.linspace(0, 1, 3*240*320).reshape(3, 240, 320)
        return {CAMERAS[0]: image, CAMERAS[1]: image.flip(2), STATE: torch.ones(7),
                "action": idx.clamp(max=end-1).float()[:, None].expand(-1, 7) / 100,
                "action_is_pad": idx >= end}

    def denormalize_action(self, x):
        return x * 0.1


class ACTTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(min(4, threads))

    def test_two_unequal_episodes(self):
        indices, batch = probe_batch(Fixture())
        self.assertEqual(indices, [0, 78, 200, 252, 253, 271, 272, 544])
        self.assertEqual(batch["action_is_pad"].sum(1).tolist(), [0, 0, 0, 0, 1, 19, 0, 19])

    def test_reject_privileged_signals(self):
        class Leaked(Fixture):
            def __getitem__(self, i):
                return {**super().__getitem__(i), "observation.peg": torch.zeros(3)}

        with self.assertRaisesRegex(ValueError, "keys"):
            probe_batch(Leaked())

    def test_reject_lookahead_and_mask_corruption(self):
        class Corrupt(Fixture):
            def __getitem__(self, i):
                row = super().__getitem__(i)
                if i == self.lengths[0]-1:
                    if self.change_mask:
                        row["action_is_pad"][-1] = False
                    else:
                        row["action"][-1] = super().__getitem__(i+1)["action"][0]
                return row

        for change_mask in (True, False):
            dataset = Corrupt()
            dataset.change_mask = change_mask
            with self.subTest(change_mask=change_mask), self.assertRaises(ValueError):
                probe_batch(dataset)

    def test_official_act_forward_backward_and_reset(self):
        report = smoke(Fixture(), "cpu")
        self.assertEqual(report["policy"], "ACTPolicy")
        self.assertTrue(report["use_vae"])
        self.assertEqual(report["chunk_shape"], [1, 20, 7])
        self.assertEqual(report["actions_after_reset"], 4)
        self.assertEqual(report["optimizer_steps"], 0)
        self.assertGreater(report["parameter_gradient_norm"], 0.)
        self.assertEqual(report["nonzero_padded_gradients"], 0)
        self.assertEqual(report["inference_keys"], [*CAMERAS, STATE])
