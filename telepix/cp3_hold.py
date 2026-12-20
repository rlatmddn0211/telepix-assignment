"""Measure whether the same proprioception precedes different ACT targets."""

import argparse
import json
from pathlib import Path

import numpy as np

from .cp3_raw import CAMS, INIT, check, load_trace, targets, write_json


def analyze(root):
    ids = json.loads((root / "index/train100.json").read_text())
    equal = 0
    values = {name: [] for name in (*CAMS, "history_arm_rad", "target_rad")}
    for stem in ids:
        folder = root / "raw" / stem
        _, t = load_trace(folder)
        state, actions = targets(t)
        k = int(np.flatnonzero(t["stage"] == "transfer")[0])
        i, j = k - INIT - 8, k - INIT
        check(t["stage"][k-8] == "hold" and i >= 20 and len(state) >= j+20, "Anchor outside trace")
        equal += int(np.array_equal(state[i], state[j]))
        values["history_arm_rad"].append(float(abs(state[i-20,:6] - state[j-20,:6]).max()))
        values["target_rad"].append(float(abs(actions[i:i+20,:6] - actions[j:j+20,:6]).max()))
        for cam in CAMS:
            rgb = np.load(folder / f"{cam}.npy", mmap_mode="r")
            values[cam].append(float(abs(rgb[k-8].astype("i2") - rgb[k]).mean()))
    return dict(episodes=len(ids), equal_state_f32=equal, before_transfer_s=.4,
                camera_metric="mean absolute channel difference in 0..255",
                ranges={key: dict(min=min(v), median=float(np.median(v)), max=max(v))
                        for key, v in values.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    write_json(args.out, analyze(args.root))
