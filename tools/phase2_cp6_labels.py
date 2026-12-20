"""Audit CP6 exposure and compare three frozen ACT policies on the same train inputs.

PYTHONPATH=. MUJOCO_GL=egl .venv-act/bin/python tools/phase2_cp6_labels.py
Observations are saved RGB and measured state only. Cartesian predictions are
forward kinematics of commanded targets, not simulated endpoints or rollouts.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from telepix.act_smoke import CAMERAS, STATE, CHUNK, EXECUTE
from telepix.cp3_raw import check, digest, write_json
from telepix.cp4_control import MotionLimiter
from telepix.cp4_policy import ACTRunner
from telepix.phase2.bench import SOLAR, make_bench
from telepix.phase2.cp5_a_plan import HIGH, HIGH_TOL_MM, OPEN_MM
from telepix.phase2.cp5_export import MODEL
from telepix.phase2.cp5_sources import CHECKPOINT, NORMALS
from telepix.phase2.cp6_data import JOB, ROOT, matched_data, mix, normal_plan, settings
from telepix.phase2.cp6_train import load_policy
from telepix.phase2.placements import read
from telepix.phase2.train import checkpoint, load_policy as load_parent

OUT = Path("results/phase2/cp6/diagnosis")
WEIGHTS = {"cp4": MODEL, **{arm: JOB / arm / "step_300000.pt" for arm in ("base", "recovery")}}


def weights():
    check(digest(MODEL) == CHECKPOINT, "Changed parent")
    saved = checkpoint(MODEL)
    info = saved["info"]
    data, anchors = matched_data(info)
    n = info["rows"]
    ref, _ = normal_plan(n, saved["rng"]["shuffle"])
    joined = mix(ref, anchors, data, info)
    hashes, counts = {}, {}
    for arm, plan in zip(("base", "recovery"), (ref, joined), strict=True):
        cfg = read(JOB / arm / "config.json")
        check(settings(arm, plan, saved["config"]) == cfg, "Plan or code mismatch")
        hashes[arm] = cfg["schedule_sha256"]
        counts[arm] = np.bincount(plan.ravel(), minlength=n+len(data))
    normal = np.arange(n+len(data)) < n
    counts["removed"] = (counts["base"] - counts["recovery"]) * normal
    counts["added"] = counts["recovery"] * ~normal
    check(counts["removed"].sum() == counts["added"].sum() == 80000, "Unexpected replacement count")
    return info, data, counts, hashes


def collect(info, data, counts):
    """Read expert traces at sampled indices. Keep the horizon and its padding explicit."""
    n = info["rows"]
    arrays, probes = defaultdict(list), []
    originals = {r["placement_id"] for r in data.episodes.values() if r["variant"] == "original"}
    check(len(originals) == 40, "Wrong paired set")
    for row in info["episodes"] + list(data.episodes.values()):
        normal = row.get("kind") == "expert"
        role = "normal" if normal else row["variant"]
        base = row["start"] + (0 if normal else n)
        ids = base + np.arange(row["length"] if normal else row["count"])
        if not counts["recovery"][ids].any():
            continue
        start = (np.arange(row["length"]) + row["raw_start"] if normal else
                 np.array([data.anchors[j-n]["index"] for j in ids]))
        folder = (NORMALS/"raw" if normal else ROOT/"branches") / row["id"]
        with np.load(folder/"trace.npz", allow_pickle=False) as t:
            actions, tcp = t["action"], t["tcp_m"]*1000
            phases, obs, ticks = t["phase"], t["state"], t["ms"]
            check(np.array_equal(t["rgb_ms"], ticks[:-1]) and len(actions) == row["length"] + row.get("raw_start", 0),
                  "Episode alignment changed")
            future = start[:, None] + np.arange(CHUNK)
            valid = future < len(actions)
            indices = np.minimum(future, len(actions)-1)
            pre = start < np.flatnonzero(phases == "grasp")[0]
            top = pre & (abs(tcp[start, 2]-HIGH) <= HIGH_TOL_MM) & (obs[start, 6]*1000 >= OPEN_MM)
            dz4 = tcp[np.minimum(start+EXECUTE, len(actions)), 2] - tcp[start, 2]
            fields = dict(idx=ids, phase=phases[start], top=top, dz4=dz4, role=np.repeat(role, len(ids)),
                          valid=valid, closure=actions[indices, 6], tokens=phases[indices])
            for key, values in fields.items():
                arrays[key].append(values)
            if row["placement_id"] not in originals:
                continue
            stages = {}
            if not normal:
                stages["align_start"] = int(np.flatnonzero(np.isin(phases, ["coarse", "fine"]))[0])
            if role in ("normal", "original"):
                for label in (["fine"] if not normal else []) + ["descend", "close", "lift"]:
                    stages[label] = int(np.flatnonzero(phases == label)[0])
                stages["last_before_lift"] = max(i for i in range(stages["lift"]) if ticks[i] in t["query_ms"])
                stages["last_before_close"] = max(i for i in range(stages["close"]) if ticks[i] in t["query_ms"])
                if not normal:
                    stages["brake"] = 0
            if not stages:
                continue
            images = {k: np.load(folder/(k.rsplit(".", 1)[1]+".npy"), mmap_mode="r") for k in CAMERAS}
            z = t["telemetry"]
            vel, prev, qtime = t["velocity"], t["prev_target"], t["query_ms"]
            for stage, i in stages.items():
                check(i+CHUNK <= len(actions), "Padded probe")
                board = z[max(0, i*50-1), 12:15]
                probes.append(dict(role=role, stage=stage, placement=row["placement_id"], id=row["id"],
                                   index=i, query=bool(ticks[i] in qtime), radius=float(row.get("radius_mm", 0)),
                                   state=obs[i], rgb={k: x[i].copy() for k, x in images.items()},
                                   velocity=vel[i], prev=prev[i], tcp=tcp[i], board=board,
                                   target=actions[i:i+CHUNK]))
    return {k: np.concatenate(values) for k, values in arrays.items()}, probes


def weighted_counts(x, w):
    def histogram(keys, weights):
        return {str(k): int(v) for k in np.unique(keys) if (v := weights[keys == k].sum())}

    w = w[x["idx"]]
    shut = x["closure"]
    valid = x["valid"]
    top = x["top"]
    return dict(
        count=int(w.sum()), starts=histogram(x["phase"], w),
        valid_tokens=histogram(x["tokens"], valid*w[:, None]),
        all_open_first4=int(w[(shut[:, :EXECUTE] <= 1e-8).all(1)].sum()),
        all_open_full_valid_horizon=int(w[((shut <= 1e-8) | ~valid).all(1)].sum()),
        high_open_pregrasp=int(w[top].sum()),
        high_static_z_200ms=int(w[top & (abs(x["dz4"]) < .3)].sum()),
        high_descend_over_1mm_200ms=int(w[top & (x["dz4"] < -1.)].sum()))


@torch.inference_mode()
def predict(policy, info, probes):
    runner = ACTRunner(policy, info)
    predictions = []
    for start in range(0, len(probes), 16):
        rows = probes[start:start+16]
        obs = {k: torch.from_numpy(np.stack([p["rgb"][k] for p in rows])).permute(0, 3, 1, 2)
               .contiguous().float().div_(255).to(runner.device) for k in CAMERAS}
        states = torch.tensor(np.stack([p["state"] for p in rows]), dtype=torch.float32)
        obs[STATE] = ((states-runner.state_mean)/runner.state_scale).to(runner.device)
        chunk = policy.predict_action_chunk(obs)
        predictions.extend((chunk.cpu()*runner.action_scale+runner.action_mean).double().numpy())
    check(np.shape(predictions) == (len(probes), CHUNK, 7) and np.isfinite(predictions).all(), "Bad inference")
    return predictions


def measurements(model, scratch, p, prediction):
    def fk(action):
        scratch.qpos[:6] = action[:6]
        mj.mj_fwdPosition(model, scratch)
        return scratch.site("tcp").xpos.copy()*1000

    limiter = MotionLimiter(model)
    limiter.applied = p["prev"].copy()
    limiter.velocity = p["velocity"].copy()
    applied = np.stack([limiter.apply(x) for x in prediction[:EXECUTE]])
    expert = p["target"]
    a4 = fk(applied[-1])
    raw4 = fk(prediction[EXECUTE-1])
    ref = fk(expert[EXECUTE-1])
    r20 = fk(expert[-1])
    pos, goal = p["tcp"], p["board"]
    return dict(dx4=float(a4[0]-pos[0]), dy4=float(a4[1]-pos[1]), dz4=float(a4[2]-pos[2]),
                raw4_error=float(np.linalg.norm(raw4-ref)),
                raw4_xy_error=float(np.linalg.norm(raw4[:2]-ref[:2])),
                raw4_dy=float(raw4[1]-pos[1]),
                limiter4_shift=float(np.linalg.norm(a4-raw4)),
                limiter4_shift_xy=float(np.linalg.norm(a4[:2]-raw4[:2])),
                raw4_grip_error=float(abs(prediction[EXECUTE-1, 6]-expert[EXECUTE-1, 6])),
                xy4_error=float(np.linalg.norm(a4[:2]-ref[:2])), z4_error=float(abs(a4[2]-ref[2])),
                xyz4_error=float(np.linalg.norm(a4-ref)), x4_abs=float(abs(a4[0]-goal[0])),
                y4_abs=float(abs(a4[1]-goal[1])), closure_cmd4=float(applied[-1, 6]),
                grip4_error=float(abs(applied[-1, 6]-expert[EXECUTE-1, 6])),
                arm_limited=bool(np.max(abs(applied[:, :6]-prediction[:EXECUTE, :6])) > 1e-10),
                xyz20_raw_error=float(np.linalg.norm(fk(prediction[-1])-r20)),
                mae4_arms_rad=float(np.mean(abs(prediction[:EXECUTE, :6]-expert[:EXECUTE, :6]))),
                mae4_grip=float(np.mean(abs(prediction[:EXECUTE, 6]-expert[:EXECUTE, 6]))))


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["role"]+"/"+r["stage"]].append(r)
    out = {}
    for group, g in groups.items():
        report = dict(count=len(g), actual_query_times=sum(r["query"] for r in g))
        for name in ("expert", *WEIGHTS):
            values = [r[name] for r in g]
            medians = {k: float(np.median([v[k] for v in values])) for k in values[0] if k != "arm_limited"}
            report[name] = dict(median=medians, arm_limited=sum(v["arm_limited"] for v in values),
                                down1=sum(v["dz4"] < -1. for v in values),
                                up1=sum(v["dz4"] > 1. for v in values))
        out[group] = report
    return out


def compare_y(rows):
    """Same measured state, previous target, speed and initial pose, different board offset."""
    grouped = {(p["placement"], p["radius"], p["role"]): p for p in rows if p["role"] in ("minus", "plus")}
    pairs = [(p, grouped[(pid, radius, "plus")]) for (pid, radius, role), p in grouped.items() if role == "minus"]
    check(len(pairs) == 99 and len(grouped) == 198, "Incorrect contrast set")
    for a, b in pairs:
        check(a["robot_sha256"] == b["robot_sha256"], "Mismatched robot")
    result = {}
    for radius in ["all"] + sorted({p["radius"] for p, _ in pairs}):
        sub = [(a, b) for a, b in pairs if radius == "all" or radius == a["radius"]]
        result[str(radius)] = dict(pairs=len(sub))
        for name in ("expert", *WEIGHTS):
            dy = np.array([[a[name]["dy4"], b[name]["dy4"]] for a, b in sub])
            result[str(radius)][name] = dict(both_signs=int(((dy[:, 0] < 0) & (dy[:, 1] > 0)).sum()),
                                             positive_contrast=int((dy[:, 1] > dy[:, 0]).sum()),
                                             median_signed_separation=float(np.median(dy[:, 1]-dy[:, 0])),
                                             median_absolute_motion=float(np.median(abs(dy))))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    info, data, counts, hashes = weights()
    arrays, probes = collect(info, data, counts)
    report = {k: weighted_counts(arrays, w) for k, w in counts.items()}
    report["synthetic"] = weighted_counts(arrays, counts["added"]*np.array(
        [False]*info["rows"] + [a["variant"] != "original" for a in data.anchors]))
    write_json(OUT/"labels_exposure.json", dict(
        schedules=hashes, counts=report,
        definitions=dict(high_open_pregrasp="pre-grasp phase, abs(TCP z - staged alignment plane) <= 0.3 mm, measured gap >= 85 mm",
                         all_open="closure <= 1e-8 over indicated positions",
                         starts="sampled time windows including repeated exposures",
                         valid_tokens="individual supervised actions over all unpadded targets",
                         high_static_z_200ms="absolute TCP height change under 0.3 mm across the first four physical steps")))
    print("Verified exposure, probing", len(probes), "fixed observations", flush=True)
    model = make_bench(SOLAR, np.zeros(2), rail_height=-3)
    scratch = mj.MjData(model)
    rows = []
    for p in probes:
        robot = np.r_[p["state"].astype("f4"), p["prev"], p["velocity"]]
        rows.append(dict(**{k: p[k] for k in ("role", "stage", "placement", "id", "index", "query", "radius")},
                         robot_sha256=sha256(robot.tobytes()).hexdigest(), expert=measurements(model, scratch, p, p["target"])))
    for name, path in WEIGHTS.items():
        policy, meta = (load_parent if name == "cp4" else load_policy)(path, args.device)
        check(meta == info, "Different normalization")
        for r, p, prediction in zip(rows, probes, predict(policy, meta, probes), strict=True):
            r[name] = measurements(model, scratch, p, prediction)
        del policy
        print(name, "done", flush=True)
    write_json(OUT/"labels_queries.json", rows)
    write_json(OUT/"labels_summary.json", dict(
        checkpoints={k: digest(p) for k, p in WEIGHTS.items()},
        source=digest(__file__), device=args.device, count=len(rows),
        scope="Open-loop training input probes only. Models receive identical RGB and measured state. No simulation rollout or success estimate.",
        metrics="TCP target positions in mm from FK after 4 commands with the recorded limiter state. "
                "raw4 uses unmodified requests. xyz20_raw_error uses the raw unexecuted 20th command. "
                "Closure is dimensionless.",
        times="Phase start indices including non-query close and lift. last_before_* denotes the last scheduled query before that phase.",
        groups=summarize(rows), paired_y=compare_y(rows)))


if __name__ == "__main__":
    main()
