"""CP3 design checks on saved CP2 data. No new demos or policy fitting."""

import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from telepix.build import HOME
from telepix.control import PERIOD, interpolate
from telepix.metrics import Metrics
from telepix.replay_cp2 import observe
from telepix.robot import step
from telepix.splits import generate_splits
from telepix.task import make_model, reset_task

WARMUP = 6
CAMS = ("external", "wrist")


def split_probe():
    """Check the proposed placement budget in integer micrometres. No rollouts."""
    return generate_splits()[1]


def precision_probe(model, report, trace):
    """Replay a logged success with a float32 storage round trip after settling."""
    data = reset_task(model, report["xy_m"])
    judge = Metrics(model)
    actions = trace["action"].copy()
    actions[WARMUP:] = actions[WARMUP:].astype(np.float32)
    prev = np.r_[HOME, 0.]
    tip_id = model.body("peg").id
    peg_offset = model.joint("peg_free").qposadr[0]
    max_tip_error = 0.
    for k, action in enumerate(actions):
        for args in interpolate(prev[:6], action[:6], prev[6], action[6]):
            step(model, data, *args)
            mj.mj_forward(model, data)
            judge.update(data, trace["stage"][k])
            if judge.failure:
                break
        if judge.failure:
            break
        tip = trace["qpos"][k+1, peg_offset:peg_offset+3]
        max_tip_error = max(max_tip_error, float(np.linalg.norm(data.xpos[tip_id] - tip)))
        prev = action
    return {"success": bool(judge.success), "failure": judge.failure,
            "last_time_s": round(data.time, 6), "max_tip_error_mm": max_tip_error * 1000}


def camera_probe(model, renderer, data, trace):
    """Use geometry IDs only for diagnostics. They never enter policy observations."""
    rows = {}
    for stage in ("approach", "grasp", "insert", "release"):
        k = np.flatnonzero(trace["stage"] == stage)[0]
        data.qpos[:] = trace["qpos"][k]
        mj.mj_fwdPosition(model, data)
        for camera in CAMS:
            renderer.update_scene(data, camera=camera)
            ids, kinds = renderer.render().transpose(2, 0, 1)
            geoms = np.where(kinds == int(mj.mjtObj.mjOBJ_GEOM), ids, -1)
            row = {}
            for name in ("peg", "socket"):
                mask = np.isin(geoms, np.flatnonzero(model.geom_bodyid == model.body(name).id))
                row[name + "_px"] = int(mask.sum())
                if stage == "approach" and name == "peg":
                    y, x = np.nonzero(mask)
                    row["peg_margin_px"] = (int(min(x.min(), 319-x.max(), y.min(), 239-y.max()))
                                            if x.size else -1)
            rows[f"{stage}/{camera}"] = row
    return rows


def hold_probe(model, renderer, trace):
    """Compare a stationary observation with the start of transfer in case 01."""
    data = mj.MjData(model)
    observations = []
    for k in (130, 138):
        data.qpos[:] = trace["qpos"][k]
        data.qvel[:] = trace["qvel"][k]
        data.time = trace["time"][k]
        mj.mj_forward(model, data)
        observations.append(observe(model, data, renderer))
    a, b = observations
    history = trace["qpos"][[110, 118], :6].astype("f4")
    chunks = trace["action"][130:150, :6] - trace["action"][138:158, :6]
    return {"raw_indices": [130, 138],
            "equal_float32_state": np.array_equal(a["state"].astype("f4"), b["state"].astype("f4")),
            "max_arm_difference_1s_earlier_rad": float(abs(history[0]-history[1]).max()),
            "max_chunk_difference_rad": float(abs(chunks).max()),
            "mean_abs_rgb_difference_0_to_255": {
                cam: float(abs(a[cam].astype(int) - b[cam]).mean()) for cam in CAMS}}


def main():
    root = Path("results/cp2")
    model = make_model()
    precision, views, targets = {}, [], []
    result = {"numpy": np.__version__, "mujoco": mj.__version__, "split_dry_run": split_probe()}
    with mj.Renderer(model, 240, 320) as renderer:
        for number in range(1, 11):
            case = f"case_{number:02d}"
            report = json.loads((root / f"{case}.json").read_text())
            with np.load(root / f"{case}.npz", allow_pickle=False) as f:
                trace = dict(f)
            actions = trace["action"]
            if not report["success"] or actions.shape != (278, 7):
                raise ValueError(f"Expected the original successful CP2 trace in {case}")
            np.testing.assert_allclose(trace["time"], np.arange(len(actions)+1) * PERIOD, rtol=0, atol=1e-9)
            np.testing.assert_array_equal(actions[:WARMUP], np.tile(np.r_[HOME, 0.], (WARMUP, 1)))
            targets.append(actions[WARMUP:])
            if number == 1:
                result["case_01_hold"] = hold_probe(model, renderer, trace)
                renderer.enable_segmentation_rendering()
            views.append(camera_probe(model, renderer, mj.MjData(model), trace))
            precision[case] = precision_probe(model, report, trace)
    result["camera_ranges"] = {}
    for anchor in views[0]:
        stats = {}
        for field in views[0][anchor]:
            values = [row[anchor][field] for row in views]
            stats[field] = [min(values), max(values)]
        result["camera_ranges"][anchor] = stats
    actions = np.concatenate(targets)
    result["cp2"] = {"episodes": len(views), "init_commands": WARMUP,
                     "policy_rows": len(actions), "rgb_bytes_uint8": len(actions) * 2 * 320 * 240 * 3,
                     "max_float32_rounding_by_axis": abs(actions - actions.astype("f4")).max(0).tolist(),
                     "action_std_by_axis": actions.std(0).tolist(),
                     "float32_replays": precision}
    path = Path("outputs/cp3_preflight.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(path.read_text())


if __name__ == "__main__":
    main()
