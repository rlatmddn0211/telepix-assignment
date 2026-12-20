"""Compare the uninterrupted and restarted CP4 verification-only training runs."""

import argparse
import json
from pathlib import Path

import torch

from .cp3_raw import check, digest, write_json
from .train_act import _checkpoint, _model_sha256, load_policy


def _same(a, b):
    if type(a) is not type(b):
        return False
    if torch.is_tensor(a):
        return a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def compare(root):
    """Verify the next update after restart as well as the full final training state."""
    continuous, resumed = root / "continuous", root / "resumed"
    checkpoint = _checkpoint(resumed / "latest.pt")
    cfg = checkpoint["config"]
    check(cfg["subset"] == "train10" and cfg["smoke_batches"] > 0
          and checkpoint["epoch"] == 2, "Require two shortened epochs on train10")
    reference = _checkpoint(continuous / "latest.pt", cfg)
    for key in ("model", "optimizer", "rng", "epoch", "updates"):
        check(_same(checkpoint[key], reference[key]), f"Resume changed {key}")
    del reference
    rows = []
    for epoch in (1, 2):
        name = f"epoch_{epoch:03d}"
        a, b = (json.loads((folder / f"{name}.json").read_text()) for folder in (continuous, resumed))
        for key in ("epoch", "updates", "before_sha256", "first_update", "after_sha256", "diagnostics"):
            check(a[key] == b[key], f"Different {key} in epoch {epoch}")
        check(b["epoch"] == epoch and b["updates"] == epoch*cfg["smoke_batches"],
              "Inconsistent report counters")
        if rows:
            check(rows[-1]["after_sha256"] == b["before_sha256"], "Skipped checkpoint")
        check(b["before_sha256"] != b["first_update"]["model_sha256"]
              and b["before_sha256"] != b["after_sha256"], "No weight change")
        candidate = resumed / f"{name}.pt"
        policy, info = load_policy(candidate, "cpu")
        check(not policy.training and info == checkpoint["info"] and
              _model_sha256(policy) == b["after_sha256"], "Invalid reloaded policy")
        if epoch == 2:
            check(_same(policy.state_dict(), checkpoint["model"]), "Final candidate mismatch")
        del policy
        b["checkpoint_sha256"] = digest(candidate)
        rows.append(b)
    return dict(passed=True, verification_only=True, config=cfg,
                updates_per_branch=checkpoint["updates"], branches=["continuous", "resumed"],
                first_resumed_indices_equal=True, first_resumed_loss_equal=True,
                first_resumed_weights_equal=True, final_weights_equal=True,
                final_optimizer_equal=True, final_rng_equal=True,
                reloaded_candidates_equal=True, resumed_epochs=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = compare(args.root)
    write_json(args.out, report)
    print(f"Exact resume after epoch 1, {report['updates_per_branch']} updates per branch: {args.out}")


if __name__ == "__main__":
    main()
