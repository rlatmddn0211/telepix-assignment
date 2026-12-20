"""CP5 Y diagnostics: visibility and ideal image displacement at frozen handovers.

Run with PYTHONPATH=. MUJOCO_GL=egl .venv/bin/python tools/cp5_y_optics.py
This uses privileged calibration and board pose only for offline measurement.
No re-simulated action, admission change, or ACT update.
"""

import csv
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from telepix.cp3_raw import check, digest
from telepix.phase2.bench import SOLAR, make_bench
from telepix.phase2.cp5_sources import ROOT, NORMALS, PARENTS
from telepix.phase2.placements import read
from telepix.phase2.recorder import fingerprint
from telepix.robot import reset

OUT = Path("results/phase2/cp5/y_axis")
RESERVE = ROOT.parent / "reserve_v1"
ORIGINAL = ROOT / "diagnostics/observe/results.json"
EXTRA = RESERVE / "observe/results.json"
CAMS = ("wrist", "external")
SIDES = ("minus", "plus")
W, H = 320, 240


def samples():
    """Use exactly the camera frames and matched normal controls of the Y probe."""
    dev = read(ORIGINAL)
    reserve = read(EXTRA)
    check(digest(ORIGINAL) == reserve["original_sha256"]
          and digest(ROOT / "physical.jsonl") == dev["physical_sha256"]
          and digest(RESERVE / "source.json") == reserve["source_sha256"], "Stale inputs")
    tr = dev["decisions"]["A_y"]["rgb_state"]["predictions"]
    rs = [r for r in reserve["predictions"] if r["mode"] == "rgb_state" and r["decision"] == "A_y"]
    for bank, group, size in (("train", tr, 40), ("reserve", rs, 19)):
        ids = {r["placement_id"] for r in group}
        check(len(ids) == size and len(group) == 2*size, "Unexpected Y cohort")
        for pid in sorted(ids):
            pair = {r["source"]: r for r in group if r["placement_id"] == pid}
            check(set(pair) == {"expert", "policy"} and pid.startswith(bank+"_"), "Bad control")
            yield bank, pair["policy"]
            yield bank, pair["expert"]


def observation(bank, row, data, physics):
    pid, ms = row["placement_id"], row["ms"]
    policy = row["source"] == "policy"
    if bank == "train":
        folder = PARENTS if policy else NORMALS
    else:
        folder = RESERVE / ("parents" if policy else "normals")
    folder = folder / "raw" / (("act_" if policy else "") + pid)
    audit = read(folder / "audit.json")
    for key in ("trial.json", "trace.npz", "wrist.npy", "external.npy"):
        check(digest(folder / key) == audit["files"][key], "Raw input mismatch")
    meta = read(folder / "trial.json")
    check(meta["files_version"] == physics and meta["mujoco"] == mj.__version__
          and meta["placement_id"] == pid and meta["rail_mm"] == -3, "Changed source")
    with np.load(folder / "trace.npz") as t:
        i, = np.flatnonzero(t["ms"] == ms)
        j, = np.flatnonzero(t["rgb_ms"] == ms)
        state, telem = t["qpos"][i], t["telemetry"][ms-1]
    # Isolated renderer only. Restore the measured whole pose at the recorded tick.
    data.qpos[:] = state
    mj.mj_forward(data.model, data)
    tcp = data.site("tcp").xpos*1000.
    board = data.body("part").xpos*1000.
    np.testing.assert_allclose(np.r_[tcp, board], telem[9:15], rtol=0, atol=1e-6)
    check(telem[16] == 0 and telem[15] > 0, "Expected pre-contact placement")
    return {c: np.load(folder / (c+".npy"), mmap_mode="r")[j] for c in CAMS}, board, tcp


def project(model, data, camera, xyz):
    """World millimeters to top-left image coordinates, integer pixel centers."""
    i = model.cam(camera).id
    local = (xyz-1000*data.cam_xpos[i]) @ data.cam_xmat[i].reshape(3, 3)
    check(np.all(local[..., 2] < 0), "Behind camera")
    focal = H / (2*np.tan(np.deg2rad(model.cam_fovy[i]/2)))
    return ([W/2-.5, H/2-.5] + local[..., :2]/(-local[..., 2:3])*[focal, -focal])


def cyan(frame):
    """Raw RGB cue. No measured coordinates or segment IDs enter this mask."""
    r, g, b = frame.astype(float).transpose(2, 0, 1)
    return (g >= 40) & (g >= 2*r) & (b >= .9*g) & (g >= .65*b)


def optics(model, data, renderer, camera, image, board, tcp):
    renderer.update_scene(data, camera=camera)
    seg = renderer.render()
    part = (seg[..., 0] == model.geom("visual_solar_pcb").id) & (
        seg[..., 1] == int(mj.mjtObj.mjOBJ_GEOM))
    color = cyan(image)
    metrics = {"visible_pixels": int(part.sum()), "cyan_pixels": int(color.sum()),
               "color_iou": float((part & color).sum() / (part | color).sum())}
    rotation = data.body("part").xmat.reshape(3, 3)
    dy = float(board[1]-tcp[1])
    for name, side in zip(SIDES, (-1, 1), strict=True):
        center = board + rotation @ [0, side*50., SOLAR.half_height]
        p = project(model, data, camera, center)
        # Purely analytic no-Y-error reference with identical camera, X, Z, rotation.
        q = project(model, data, camera, center-[0., dy, 0.])
        edge = center + np.array([[x, -side*3., 0.] for x in range(-35, 36)]) @ rotation.T
        x, y = np.rint(project(model, data, camera, edge)).astype(int).T
        valid = (x >= 0) & (x < W) & (y >= 0) & (y < H)
        x, y = x[valid], y[valid]
        # Distinct world samples can project to the same pixel.
        record = dict(u_px=float(p[0]), v_px=float(p[1]), du_px=float(p[0]-q[0]),
                      dv_px=float(p[1]-q[1]), shift_px=float(np.linalg.norm(p-q)),
                      samples_in_frame=int(valid.sum()), samples_geom=int(part[y,x].sum()),
                      samples_cyan=int(color[y,x].sum()),
                      samples_joint=int((part[y,x] & color[y,x]).sum()))
        metrics.update({name+"_"+k: v for k,v in record.items()})
    return {camera+"_"+k: v for k,v in metrics.items()}


def summary(rows):
    result = {"n": len(rows), "positions": [r["placement_id"] for r in rows]}
    if not rows:
        return result
    for camera in CAMS:
        def values(k):
            return np.array([r[camera+"_"+k] for r in rows])
        metrics = dict(min_color_iou=float(min(values("color_iou"))),
                       median_color_iou=float(np.median(values("color_iou"))),
                       median_visible_pixels=float(np.median(values("visible_pixels"))))
        for side in SIDES:
            joint = values(side+"_samples_joint")
            shift = values(side+"_shift_px")
            metrics[side] = dict(median_joint_samples=float(np.median(joint)),
                                 min_joint_samples=int(min(joint)),
                                 total_joint_samples=int(joint.sum()),
                                 median_shift_px=float(np.median(shift)),
                                 subpixel=int(sum(shift < 1)))
        max_shift = np.maximum(values("minus_shift_px"),values("plus_shift_px"))
        metrics["both_subpixel"] = int(sum(max_shift < 1))
        result[camera] = metrics
    return result


def main():
    # All scenes differ only in the initial free-body pose, overwritten from qpos.
    model = make_bench(SOLAR, rail_height=-3)
    data = reset(model)
    physics = fingerprint()
    rows = []
    with mj.Renderer(model, H, W) as renderer:
        renderer.enable_segmentation_rendering()
        for bank, item in samples():
            rgb, board, tcp = observation(bank, item, data, physics)
            dy = float(board[1]-tcp[1])
            check(item["label"] == ("nominal" if abs(dy) <= .2 else "plus" if dy > 0 else "minus"),
                  "Y label mismatch")
            row = dict(bank=bank, placement_id=item["placement_id"], source=item["source"],
                       ms=item["ms"], label=item["label"], predicted=item["predicted"],
                       correct=item["label"] == item["predicted"], to_board_y_mm=dy,
                       h_mm=float(tcp[2]-board[2]))
            for c in CAMS:
                row.update(optics(model, data, renderer, c, rgb[c], board, tcp))
            rows.append(row)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/"optics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    groups = {}
    for bank in ("train", "reserve"):
        for source in ("policy", "expert"):
            group = [r for r in rows if r["bank"] == bank and r["source"] == source]
            groups[bank+"_"+source] = summary(group)
            for correct, key in ((True,"correct"),(False,"missed")):
                groups[bank+"_"+source+"_"+key] = summary([r for r in group if r["correct"] == correct])
    report = dict(original_sha256=digest(ORIGINAL), reserve_sha256=digest(EXTRA),
                  csv_sha256=digest(OUT/"optics.csv"), script_sha256=digest(__file__),
                  summary=groups, training_eligible=False, updates=0,
                  resolution=[W,H], samples_per_edge=71, edge_inset_mm=3,
                  shift="Ideal projected world Y error of top edge midpoint vs same pose centred only in Y. Magnitude in pixels, even when occluded.",
                  sample="At x=-35..35, y=+-47 mm on board top, nearest pixel in frame. Joint means both replayed geom ID and recorded RGB cyan. Not independent pixel counts.",
                  caveat="Offline only. Uses camera calibration and ground truth pose. Sensor noise and real-world appearance are not tested.")
    (OUT/"optics.json").write_text(json.dumps(report, allow_nan=False, indent=2)+"\n")
    print(json.dumps(groups["train_policy_missed"],indent=2))


if __name__ == "__main__":
    main()

