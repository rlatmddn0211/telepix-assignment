"""CP4 design measurements. Training demonstrations only, no parameter updates."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from telepix.build import HOME
from telepix.control import MARGIN, MAX_ACCEL, MAX_SPEED, PERIOD, check_limits, interpolate
from telepix.cp3_raw import INIT, load_trace, targets, write_json
from telepix.events import EventJudge
from telepix.robot import step
from telepix.task import SOCKET, make_model, reset_task


def _read(root, name):
    if name not in ("train10", "train100"):
        raise ValueError("Expected a training subset")
    stems = json.loads((root / "index" / f"{name}.json").read_text())
    expected = {"train10": 10, "train100": 100}[name]
    if (len(stems) != expected or len(set(stems)) != expected
            or not all(s.startswith("train_") and Path(s).name == s for s in stems)):
        raise ValueError("Unexpected training ID")
    return stems


def control_probe(root):
    """Compare continuous and incorrectly stopped segments. Check the braking envelope."""
    model = make_model()
    cases = _read(root, "train100")
    if cases[:10] != _read(root, "train10"):
        raise ValueError("Mismatched training subsets")
    traces = [load_trace(root / "raw" / stem)[1] for stem in cases]
    paths = np.stack([targets(t)[1].astype("f8") for t in traces])
    h, dv = PERIOD, MAX_ACCEL * PERIOD
    initial = np.broadcast_to(np.r_[HOME, 0.], (len(cases), 1, 7))
    changes = np.diff(paths, axis=1, prepend=initial)
    speed = changes[:, :, :6] / h
    zeros = np.zeros_like(speed[:, :1])
    acc = np.diff(speed, axis=1, prepend=zeros, append=zeros) / h
    invalid = (abs(speed.reshape(len(cases), -1, 4, 6)[:, :, [0, -1]]) > dv).any(axis=(2, 3))
    m = np.arange(1, math.ceil(MAX_SPEED / dv) + 1)

    def brake(dist):
        limit = np.maximum(dist[..., None], 0.) / (m * h) + (m - 1) * dv / 2
        return np.minimum(MAX_SPEED, limit.min(-1))

    q = np.concatenate((initial, paths[:, :-1]), axis=1)[:, :, :6]
    v = np.concatenate((zeros, speed[:, :-1]), axis=1)
    lower, upper = model.jnt_range[:6].T
    low = np.maximum(v - dv, -brake(q - lower - MARGIN))
    high = np.minimum(v + dv, brake(upper - MARGIN - q))
    violations = (speed < low - 1e-10) | (speed > high + 1e-10)
    for path in paths:
        check_limits(model, np.vstack([HOME, path[:, :6]]), "CP3 targets")
    return {"episodes": len(cases), "rows": len(cases)*paths.shape[1],
            "peak_rad_s": float(abs(speed).max()), "peak_rad_s2": float(abs(acc).max()),
            "max_delta_closure": float(abs(changes[:, :, 6]).max()),
            "blocks": int(invalid.size), "false_stop_violations": int(invalid.sum()),
            "episodes_with_false_stop": int(invalid.any(1).sum()),
            "continuous_velocity_violations": int(violations.any(2).sum()),
            "closure_range": [float(paths[:, :, 6].min()), float(paths[:, :, 6].max())],
            "max_arm_delta_from_home_rad": {str(n): float(abs(paths[:, n-1, :6]-HOME).max())
                                             for n in (1, 4, 20)}}


def _sensitivity(args):
    """Apply a fixed smooth joint offset for a requested release TCP perturbation.

    Use the Jacobian at the commanded release point, then measure the actual FK
    of the perturbed target. The peg is a free body throughout each replay.
    """
    root, stem = args
    model = make_model()
    report, trace = load_trace(root / "raw" / stem)
    actions = trace["action"].copy()
    actions[INIT:] = targets(trace)[1]
    start = int(np.flatnonzero(trace["stage"] == "transfer")[0])
    end = int(np.flatnonzero(trace["stage"] == "insert")[0])
    release = int(np.flatnonzero(trace["stage"] == "release")[0])
    u = np.clip((np.arange(1, len(actions)+1)-start) / (end-start), 0., 1.)
    blend = u**3 * (10 - 15*u + 6*u**2)
    scratch = mj.MjData(model)
    tcp = scratch.site("tcp")
    scratch.qpos[:6] = actions[release-1, :6]
    mj.mj_fwdPosition(model, scratch)
    origin = tcp.xpos.copy()
    jac = np.empty((6, model.nv))
    mj.mj_jacSite(model, scratch, jac[:3], jac[3:], tcp.id)
    trials = {}
    offsets = [(0., dz) for dz in (0., .05, .1, .25, -.25, -.5)]
    offsets += [(dx, 0.) for dx in (-3.5, -2., 2., 3.5)]
    for dx, dz in offsets:
        delta = np.array([dx, 0., dz, 0., 0., 0.]) * .001
        dq = np.linalg.solve(jac[:, :6], delta)
        plan = actions.copy()
        plan[:, :6] += blend[:, None] * dq
        check_limits(model, np.vstack([HOME, plan[:, :6]]), "perturbed")
        scratch.qpos[:6] = plan[release-1, :6]
        mj.mj_fwdPosition(model, scratch)
        realized = 1000 * (tcp.xpos - origin)
        data = reset_task(model, report["xy_m"])
        judge = EventJudge(model)
        prev = np.r_[HOME, 0.]
        depth = None
        for k, action in enumerate(plan):
            for cmd in interpolate(prev[:6], action[:6], prev[6], action[6]):
                step(model, data, *cmd)
                mj.mj_forward(model, data)
                judge.update(data)
                if judge.failure or judge.success:
                    break
            if k == release-1 and judge.failure is None:
                depth = float(1000 * (SOCKET[2] - data.body("peg").xpos[2]))
            if judge.failure or judge.success:
                break
            prev = action
        result = judge.finish()
        trials[f"x{dx:+g}_z{dz:+g}"] = {
            "requested_xz_mm": [dx, dz], "realized_xyz_mm": realized.tolist(),
            "planned_open_ms": round(1000 * PERIOD * release),
            "depth_at_planned_open_mm": depth, "depth23": "depth23" in judge.events_ms,
            "events_ms": result["events_ms"], "stop_ms": result["elapsed_ms"],
            "success": bool(judge.success), "failure": judge.failure}
    return stem, trials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/cp3/v1"))
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("outputs/cp4_preflight.json"))
    args = parser.parse_args()
    controls = control_probe(args.root)
    print(controls, flush=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = dict(pool.map(_sensitivity, [(args.root, s) for s in _read(args.root, "train10")]))
    summary = []
    for label in next(iter(rows.values())):
        cases = [v[label] for v in rows.values()]
        summary.append({"requested_xz_mm": cases[0]["requested_xz_mm"],
                        "successes": sum(c["success"] for c in cases),
                        "reached_23mm": sum(c["depth23"] for c in cases),
                        "failures": dict(Counter(c["failure"] for c in cases if not c["success"]))})
    result = dict(mujoco=mj.__version__, optimizer_steps=0, controls=controls, train10=summary, trials=rows)
    print(summary, flush=True)
    write_json(args.out, result)


if __name__ == "__main__":
    main()
