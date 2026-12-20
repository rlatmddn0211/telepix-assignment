"""Camera-sensitivity control, excluded from sampling and every approval decision.

The 17 scenes share identical open-hand commands from the central normal. Each
board starts on its own stand. Query ACT once at each of three heights. Compute
the TCP setpoint by FK after four rate-limited targets without executing them.
"""
from copy import copy, deepcopy

import mujoco as mj
import numpy as np
import torch

from ..cp3_raw import CAMS, check, digest
from ..cp4_policy import ACTRunner
from .cp5_sources import CHECKPOINT, JOB, NORMALS, ROOT
from .placements import freeze, read
from .recorder import create, load, metadata
from .runner import images
from .train import load_policy


def pose(model, scratch, command):
    scratch.qpos[:6] = command[:6]
    mj.mj_fwdPosition(model, scratch)
    return scratch.site("tcp").xpos.copy()*1000


def main():
    torch.set_num_threads(1)
    checkpoint = JOB/"train50/epoch_234.pt"
    check(digest(checkpoint) == CHECKPOINT, "Changed policy")
    policy, info = load_policy(checkpoint, "cuda")
    policy.requires_grad_(False)
    runner = ACTRunner(policy, info, 4)
    normal, trace = load(NORMALS/"raw/train_12_00")
    times = (2500, 2900, 3100)
    fixed = {}
    for axis in (0, 1):
        for shift in (0, -1, 1, -2, 2, -4, 4, -8, 8):
            if axis == 1 and not shift:
                continue
            xy = normal["xy_um"].copy()
            xy[axis] += shift * 1000
            check(max(map(abs, xy)) <= 10000, "Outside design envelope")
            sim = create(metadata(dict(placement_id="sensitivity", split="dev", xy_um=xy)))
            with mj.Renderer(sim.model, 240, 320) as renderer:
                for ms in times:
                    while sim.ms < ms:
                        sim.advance(trace["request"][sim.ms//50])
                    check(not sim.done and "touch" not in sim.judge.events_ms, "Not an open approach")
                    frame = images(renderer, sim.data)
                    runner.reset()
                    runner.step(sim.observe(), frame)
                    limiter = deepcopy(sim.limiter)
                    for command in runner.last_chunk[:4]:
                        applied = limiter.apply(command)
                    scratch = copy(sim.data)
                    fixed[ms, axis, shift] = dict(frame=frame, state=sim.observe().astype("f4"),
                        velocity=sim.limiter.velocity, target=sim.limiter.applied,
                        h=float(sim.judge.telemetry()[11]-sim.judge.telemetry()[14]),
                        raw=pose(sim.model, scratch, runner.last_chunk[3]),
                        applied=pose(sim.model, scratch, applied))
    tests = []
    for ms in times:
        center = fixed[ms, 0, 0]
        for axis in (0, 1):
            for radius in (1, 2, 4, 8):
                a, b = [fixed[ms, axis, sign*radius] for sign in (-1, 1)]
                for key in ("state", "velocity", "target"):
                    check(np.array_equal(a[key], center[key]) and np.array_equal(b[key], center[key]),
                          f"Changed {key} at {ms}, shift {radius} on {axis}: {a[key]-b[key]}")
                delta = {c: int(np.any(a["frame"][c]!=b["frame"][c], axis=2).sum()) for c in CAMS}
                tests.append(dict(ms=ms, height_mm=center["h"], axis="XY"[axis],
                    radius_mm=radius, changed_pixels=delta, separation_mm=radius*2,
                    requested_delta_mm=float(b["raw"][axis]-a["raw"][axis]),
                    applied_delta_mm=float(b["applied"][axis]-a["applied"][axis])))
    result = dict(experiment="static-input paired visual sensitivity, fourth target FK",
                  policy=CHECKPOINT, base=normal["placement_id"], optimizer_steps=0,
                  corrections=0, pairs=tests)
    freeze(ROOT/"diagnostics/sensitivity.json", result)
    for axis in "XY":
        a = [r for r in tests if r["axis"] == axis]
        values = np.array([r["applied_delta_mm"] for r in a])
        print(axis, "same direction", sum(values > 0), "of", len(a),
              "median response (mm)", np.median(values))


if __name__ == "__main__":
    main()
