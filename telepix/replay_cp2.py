"""Audit saved commands using a fresh physics rollout without IK or state resets."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .build import HOME
from .control import STEPS, interpolate
from .robot import measure_jaws, step
from .task import make_model, reset_task


def observe(model, data, renderer):
    """Read the two 320x240 RGB views and seven physical states at one instant."""
    gap, _ = measure_jaws(model, data)
    result = {"state": np.r_[data.qpos[:6], gap]}
    for name in ("external", "wrist"):
        renderer.update_scene(data, camera=name)
        result[name] = renderer.render().copy()
    return result


def replay(model, path, renderer=None):
    """Recorded generalized coordinates are read only for the comparisons."""
    report = json.loads(path.read_text())
    xy = report.get("xy_m", np.array(report["xy_mm"]) / 1000.0)
    data = reset_task(model, xy)
    prev = np.r_[HOME, 0.]
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as f:
        times, actions, positions, velocities = (f[k] for k in ("time", "action", "qpos", "qvel"))
    if len(times) != len(actions) + 1 or len(positions) != len(times) or len(velocities) != len(times):
        raise ValueError(f"Inconsistent frame count for {path}")
    pos_error = vel_error = 0.
    for i in range(len(times)):
        if abs(data.time - times[i]) > 1e-9:
            raise AssertionError(f"Time mismatch at frame {i}")
        if not np.isfinite([*positions[i], *velocities[i], *data.qpos, *data.qvel]).all():
            raise AssertionError(f"Non-finite reference state at frame {i}")
        pos_error = max(pos_error, float(abs(data.qpos - positions[i]).max()))
        vel_error = max(vel_error, float(abs(data.qvel - velocities[i]).max()))
        if pos_error > 1e-8 or vel_error > 1e-7 or data.warning.number.any():
            raise AssertionError(f"Replay diverged at frame {i}: {pos_error=}, {vel_error=}")
        if i == len(actions):
            break
        if renderer is not None:
            obs = observe(model, data, renderer)
            for cam in ("external", "wrist"):
                image = obs[cam]
                if image.shape != (240, 320, 3) or image.dtype != np.uint8 or image.std() < 1:
                    raise AssertionError(f"{cam} image invalid at frame {i}")
        # A collision can end the last action before its 50th physics tick.
        ticks = round((times[i+1] - times[i]) / model.opt.timestep)
        if not (1 <= ticks <= STEPS) or (i < len(actions) - 1 and ticks != STEPS):
            raise AssertionError(f"Invalid control timing at frame {i}")
        action = actions[i]
        for j, args in enumerate(interpolate(prev[:6], action[:6], prev[6], action[6])):
            if j == ticks:
                break
            step(model, data, *args)
            mj.mj_forward(model, data)
        prev = action
    return {"trial": path.stem, "actions": len(actions), "states": len(times),
            "max_abs_qpos_error": pos_error, "max_abs_qvel_error": vel_error,
            "rgb_pairs": len(actions) if renderer is not None else 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--rgb", action="store_true", help="Check both cameras at every action")
    args = parser.parse_args()
    model = make_model()
    summary = json.loads((args.directory / "summary.json").read_text())
    camera = mj.Renderer(model, 240, 320) if args.rgb else None
    rows = []
    try:
        for case in summary["cases"]:
            row = replay(model, args.directory / f"case_{case['case']:02d}.json", camera)
            print(row, flush=True)
            rows.append(row)
    finally:
        if camera is not None:
            camera.close()
    if not rows or len(rows) != summary["attempts"]:
        raise AssertionError("Missing trials")
    (args.directory / "replay.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
