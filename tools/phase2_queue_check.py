"""Drive the real inference queue using a fixed biased plan. No ACT learning or scoring."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from telepix.act_smoke import CAMERAS, STATE
from telepix.cp3_raw import check, write_json
from telepix.cp4_policy import ACTRunner
from telepix.phase2.placements import ROOT, RESULTS, load, read
from telepix.phase2.recorder import create, load as load_episode, metadata
from telepix.phase2.rollout import record_policy
from telepix.phase2.runner import script


class FixedChunks(torch.nn.Module):
    """A test double that emits normalized commands and checks available observations."""

    def __init__(self, commands, stats):
        super().__init__()
        self.stub = torch.nn.Parameter(torch.zeros(()), requires_grad=False)
        self.config = SimpleNamespace(input_features={**dict.fromkeys(CAMERAS),
                                                      STATE: SimpleNamespace(shape=(7,))})
        self.commands = ((torch.tensor(commands, dtype=torch.float32) - torch.tensor(stats["mean"])) /
                         torch.tensor(stats["std"]).clamp_min(1e-6))

    def reset(self):
        self.i = 0

    def predict_action_chunk(self, obs):
        check(set(obs) == {*CAMERAS,STATE} and obs[STATE].shape == (1,7) and
              all(obs[k].shape == (1,3,240,320) for k in CAMERAS), "Unexpected policy input")
        chunk = self.commands[torch.arange(self.i,self.i+20).clamp(max=len(self.commands)-1)]
        self.i += 4
        return chunk.unsqueeze(0)


def check_queue(root, out):
    torch.set_num_threads(1)
    row = load(root)[0]
    info = read(root / "pilot1/cp3.json")
    model = create(metadata(row)).model
    # Only the fixed output fixture knows the injected bias.
    xy = np.asarray(row["xy_um"])/1000
    plan = np.array([a for _,a in script(model, xy, (0,.5))])[6:]
    runner = ACTRunner(FixedChunks(plan, info["stats"]["action"]), info, execute=4)
    with TemporaryDirectory() as tmp:
        result = record_policy(Path(tmp), row, runner, dict(test="scripted +0.5 mm"),
                               read(root/"reports/limits.json"), recover=True)
        approved = [b for b in result["branches"] if b.get("status")=="needs_observability_and_readback"]
        check(not result["success"] and len(approved) == 1 and result["hypothesis"] == "approach_xy",
              f"Automatic failure analysis or correction missing: {result}")
        branch, t = load_episode(Path(tmp)/"raw"/approved[0]["id"])
        parent, raw = load_episode(Path(tmp)/"raw"/result["id"])
        check(branch["success"] and t["rgb_ms"][0] == branch["branch_ms"] and
              np.all(np.diff(t["rgb_ms"])==50) and np.all(np.diff(raw["rgb_ms"])==200),
              "Camera cadence or prefix mismatch")
        report = dict(passed=True, scope="Fixed command fixture, not a trained model. No data admitted.",
                      policy_camera_hz=5, correction_camera_hz=20, inference_calls=runner.queries,
                      first_action_ms=int(t["ms"][0]), corrected_mm=branch["max_verify_error_mm"],
                      parent_ms=parent["elapsed_ms"], diagnosis=result)
        write_json(out/"queue_check.json",report)
        print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=RESULTS)
    check_queue(**vars(parser.parse_args()))
