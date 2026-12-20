"""Lossless CP3 materialization and independent command replay from CP2 traces."""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np

from .build import HOME
from .control import STEPS, PERIOD, interpolate, check_limits
from .metrics import Metrics
from .replay_cp2 import observe
from .robot import step
from .task import reset_task

CAMS = ("external", "wrist")
INIT = 6
SHAPE = (240, 320, 3)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def load_trace(folder):
    r = json.loads((folder / "trial.json").read_text())
    with np.load(folder / "trace.npz", allow_pickle=False) as f:
        t = dict(f)
    numeric = ("time", "qpos", "qvel", "gap", "action")
    for key in numeric:
        check(key in t and t[key].dtype == np.float64, f"Expected float64: {key}")
    check("stage" in t and t["stage"].dtype.kind == "U", "Stage labels")
    check(t["action"].ndim == 2, "Action dimensions")
    n = len(t["action"])
    for key, v in t.items():
        check(v.ndim and len(v) == n + (key != "action"), f"Length: {key}")
        if v.dtype.kind == "f":
            check(np.isfinite(v).all(), f"Non-finite: {key}")
    for key in ("time", "gap", "stage"):
        check(t[key].shape == (n+1,), f"Expected one value per state: {key}")
    # The CP1 signed gap can be slightly negative at full closure.
    check(np.all((t["gap"] >= -.001) & (t["gap"] <= .090)), "Jaw gap in metres")
    check(t["action"].shape == (n, 7), "Action width")
    check(t["qpos"].shape == (n+1, 21) and t["qvel"].shape == (n+1, 20), "State shape")
    check(np.all((t["action"][:, 6] >= 0) & (t["action"][:, 6] <= 1)), "Closure range")
    if r["success"]:
        check(n > INIT and n * PERIOD <= 15, "Episode duration")
        np.testing.assert_array_equal(t["action"][:INIT], np.tile(np.r_[HOME, 0.], (INIT, 1)))
        np.testing.assert_allclose(t["time"], np.arange(n+1)*PERIOD, rtol=0, atol=1e-9)
        check(abs(t["time"][-1] - r["duration_s"]) < 1e-9, "End time")
    return r, t


def targets(t):
    return (np.column_stack((t["qpos"][INIT:-1, :6], t["gap"][INIT:-1])).astype("f4"),
            t["action"][INIT:].astype("f4"))


def visibility(model, data, renderer):
    result = {}
    renderer.enable_segmentation_rendering()
    try:
        for camera in CAMS:
            renderer.update_scene(data, camera=camera)
            ids, kinds = renderer.render().transpose(2, 0, 1)
            geoms = np.where(kinds == int(mj.mjtObj.mjOBJ_GEOM), ids, -1)
            for name in ("peg", "socket"):
                mask = np.isin(geoms, np.flatnonzero(model.geom_bodyid == model.body(name).id))
                result[f"{camera}_{name}"] = int(mask.sum())
                if name == "peg" and camera == "external":
                    y, x = np.where(mask)
                    result["margin"] = int(min(x.min(), 319-x.max(), y.min(), 239-y.max())) if x.size else -1
    finally:
        renderer.disable_segmentation_rendering()
    return result


def replay(model, folder, renderer=None, learned=None, events=False):
    """Use float64 for physics. Optional learned array is read back from the exported dataset."""
    start = perf_counter()
    r, t = load_trace(folder)
    actions = t["action"].copy()
    n = len(actions)
    if learned is not None:
        check(r["success"] and learned.dtype == np.float32, "Invalid learning replay")
        np.testing.assert_array_equal(learned, targets(t)[1])
        actions[INIT:] = learned
    elif r["success"]:
        check_limits(model, np.vstack([HOME, actions[:, :6]]), "trace")
    d = reset_task(model, r["xy_m"])
    stats = Metrics(model)
    if events:
        from .events import EventJudge
        judge = EventJudge(model)
    output = {}
    if renderer is not None and n:
        output = {cam: np.lib.format.open_memmap(folder / f"{cam}.npy", mode="w+",
                                                dtype="uint8", shape=(n, *SHAPE)) for cam in CAMS}
    prev = np.r_[HOME, 0.]
    pos = vel = tip = gap = render_s = 0.
    seen = {}
    peg = model.joint("peg_free").qposadr[0]
    for k in range(n+1):
        check(abs(d.time - t["time"][k]) <= 1e-9, f"Time at {k}")
        pos = max(pos, float(abs(d.qpos - t["qpos"][k]).max()))
        vel = max(vel, float(abs(d.qvel - t["qvel"][k]).max()))
        tip = max(tip, float(np.linalg.norm(d.body("peg").xpos - t["qpos"][k, peg:peg+3])*1000))
        if learned is None:
            check(pos <= 1e-8 and vel <= 1e-7, f"Divergence at {k}: {pos=}, {vel=}")
        if k == n:
            break
        stage = str(t["stage"][k])
        if renderer is not None:
            before = perf_counter()
            obs = observe(model, d, renderer)
            gap = max(gap, abs(float(obs["state"][6] - t["gap"][k])))
            for cam in CAMS:
                img = obs[cam]
                check(img.shape == SHAPE and img.dtype == np.uint8 and np.ptp(img) >= 5, f"RGB at {k}")
                output[cam][k] = img
            if stage in ("approach", "grasp", "insert", "release") and stage not in seen:
                seen[stage] = visibility(model, d, renderer)
            render_s += perf_counter() - before
        action = actions[k]
        ticks = round((t["time"][k+1]-t["time"][k]) / model.opt.timestep)
        check(1 <= ticks <= STEPS and (ticks == STEPS or (not r["success"] and k == n-1)), "Partial tick")
        for j, args in enumerate(interpolate(prev[:6], action[:6], prev[6], action[6])):
            if j >= ticks:
                break
            step(model, d, *args)
            mj.mj_forward(model, d)
            stats.update(d, stage)
            if events:
                judge.update(d)
        prev = action
    if events:
        judge.finish()
        check(bool(judge.success) == r["success"], f"Event disagreement: {judge.summary()}")
    check(bool(stats.success) == r["success"], f"Physics disagreement: {stats.failure}")
    if learned is not None:
        check(tip <= .1, f"Float32 pin drift: {tip} mm")
    if renderer is not None:
        check(gap < 1e-10, f"Width error {gap}")
        for a in output.values():
            a.flush()
        if r["success"]:
            check(seen["approach"]["margin"] > 0, "Clipped starting pin")
            check(any(seen["insert"][c+"_socket"] for c in CAMS), "Hidden socket")
    return dict(n=n, qpos=pos, qvel=vel, tip_mm=tip, gap_m=gap, success=r["success"],
                visibility=seen, events=judge.summary() if events else None,
                render_s=render_s, total_s=perf_counter()-start)


def check_images(model, folder, renderer):
    """Independently render state copies around transitions, including moving midpoints."""
    _, t = load_trace(folder)
    n = len(t["action"])
    if not n:
        return {"anchors": 0, "max_rgb_delta": 0}
    imgs = {cam: np.load(folder / f"{cam}.npy", mmap_mode="r") for cam in CAMS}
    for cam, frames in imgs.items():
        check(frames.shape == (n, *SHAPE) and frames.dtype == np.uint8, f"Image array: {cam}")
    bounds = [0, *(np.flatnonzero(t["stage"][1:n] != t["stage"][:n-1])+1), n]
    indices = {int(i) for a, b in zip(bounds, bounds[1:]) for i in (a, (a+b)//2, b-1)}
    d = mj.MjData(model)
    delta = 0
    for i in sorted(indices):
        d.qpos[:] = t["qpos"][i]
        d.qvel[:] = t["qvel"][i]
        d.time = t["time"][i]
        mj.mj_fwdPosition(model, d)
        for cam in CAMS:
            renderer.update_scene(d, camera=cam)
            diff = int(abs(renderer.render().astype("i2") - imgs[cam][i]).max())
            check(diff <= 1, f"Camera mismatch at {cam}/{i}: {diff}")
            delta = max(delta, diff)
    return {"anchors": len(indices), "max_rgb_delta": delta}


def capture(model, folder, renderer, events=True):
    audit = replay(model, folder, renderer, events=events)
    audit.update(check_images(model, folder, renderer))
    audit["sha256"] = {p.name: digest(p) for p in sorted(folder.iterdir())
                       if p.suffix in (".npy", ".npz") or p.name == "trial.json"}
    write_json(folder / "audit.json", audit)
    return audit


def verify_files(folder):
    audit = json.loads((folder / "audit.json").read_text())
    required = {"trial.json", "trace.npz"}
    if audit["n"]:
        required.update(f"{cam}.npy" for cam in CAMS)
    check(set(audit["sha256"]) == required, "Incomplete or unexpected audit file set")
    for name, sha in audit["sha256"].items():
        path = folder / name
        check(path.is_file() and digest(path) == sha, f"Checksum failure: {path}")
    return audit
