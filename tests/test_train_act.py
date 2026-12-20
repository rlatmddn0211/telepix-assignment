"""Fast CPU tests for the CP4 trainer. Run using the ACT virtual environment."""

from importlib.util import find_spec
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

if find_spec("torch") is None:
    raise unittest.SkipTest("The CP4 training tests use .venv-act")

import numpy as np
import torch

from telepix import train_act as trainer
from telepix.cp4_checkpoint import _same


class TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Dropout(.3),
                                       torch.nn.Linear(4, 1))

    def forward(self, batch):
        loss = self.net(batch["x"]).square().mean()
        return loss, {"l1_loss": loss.item()}


class TrainTests(unittest.TestCase):
    def test_training_subset_only(self):
        for subset in ("val", "dev", "test", "../train10", "all"):
            with self.subTest(subset=subset), self.assertRaises(ValueError):
                trainer.verified_data(subset)

    def test_data_hash_verification(self):
        with TemporaryDirectory() as tmp, patch.object(trainer, "DATA", Path(tmp)):
            path = Path(tmp) / "train10"
            path.mkdir()
            meta = path / "cp3.json"
            meta.write_text("{}")
            files = {meta.name: trainer.digest(meta)}
            with patch.object(trainer, "_metadata", return_value=({}, "abc", files)):
                self.assertEqual(trainer.verified_data("train10"), (path, {}, "abc"))
                meta.write_text(" { }")
                with self.assertRaisesRegex(ValueError, "SHA256"):
                    trainer.verified_data("train10")

    def test_atomic_replace_and_resume_guard(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "latest.pt"
            cfg = {"subset": "train10"}
            trainer._save(path, {"config": cfg})
            with patch("torch.save", side_effect=OSError("interrupted")), self.assertRaises(OSError):
                trainer._save(path, {})
            self.assertEqual(list(Path(tmp).iterdir()), [path])
            self.assertEqual(torch.load(path, weights_only=True)["config"], cfg)
            with self.assertRaisesRegex(ValueError, "changed"):
                trainer._checkpoint(path, {"subset": "train100"})

    def test_reject_nonfinite_loss_and_gradient_before_step(self):
        x = torch.ones(16, 3)
        policy = TinyPolicy()
        optimizer = torch.optim.AdamW(policy.parameters())
        original = trainer._model_sha256(policy)
        with self.assertRaises(FloatingPointError):
            trainer._update(policy, optimizer, {"x": x*torch.nan}, 10.)
        next(policy.parameters()).register_hook(lambda g: torch.full_like(g, float("inf")))
        with self.assertRaises(RuntimeError):
            trainer._update(policy, optimizer, {"x": x}, 10.)
        self.assertEqual(trainer._model_sha256(policy), original)
        self.assertFalse(optimizer.state)

    def test_restarted_update_includes_rng_and_optimizer(self):
        def network():
            model = TinyPolicy()
            return model, torch.optim.AdamW(model.parameters(), lr=1e-5)

        gen = torch.Generator().manual_seed(123)
        def update(model, optimizer):
            indices = torch.randperm(16, generator=gen)
            x = torch.randn(16, 3)[indices] + random.random() + np.random.random()
            terms = trainer._update(model, optimizer, {"x": x}, 0.01)
            self.assertLessEqual(torch.cat([p.grad.flatten() for p in model.parameters()]).norm(),
                                 .010001)
            return indices.tolist(), terms, trainer._model_sha256(model)

        original = trainer._rng_state(gen, "cpu")
        self.addCleanup(trainer._restore_rng, original, gen)
        with TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "latest.pt"
            a, opt_a = network()
            _, _, before = update(a, opt_a)
            trainer._save(checkpoint, dict(model=a.state_dict(), optimizer=opt_a.state_dict(),
                                           rng=trainer._rng_state(gen, "cpu")))
            uninterrupted = update(a, opt_a)
            b, opt_b = network()
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            b.load_state_dict(saved["model"])
            opt_b.load_state_dict(saved["optimizer"])
            trainer._restore_rng(saved["rng"], gen)
            resumed = update(b, opt_b)
            self.assertNotEqual(before, resumed[2])
            self.assertEqual(uninterrupted, resumed)
            self.assertTrue(_same(opt_a.state_dict(), opt_b.state_dict()))
