"""Diagnostic closed-loop short trials from verified train states. No training or test data.

Run with MUJOCO_GL=egl PYTHONPATH=. .venv-act/bin/python tools/phase2_cp6_handover.py
This is a conditional test with a fixed horizon. Never include in autonomous scores.
"""
import argparse
import copy
import csv
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import time

import mujoco as mj
import numpy as np

from telepix.cp3_raw import check, digest
from telepix.phase2 import recorder, replay
from telepix.phase2.bench import SOLAR
from telepix.phase2.cp5_sources import PARENTS, NORMALS
from telepix.phase2.cp5_branches import records
from telepix.phase2.placements import read
from telepix.phase2.runner import images

JOB = Path("outputs/phase2/cp6/dual100k")
VIEW = JOB.parent.parent / "cp5/a_v2"
OUT = Path("results/phase2/cp6/diagnosis")
HORIZON = {"failure": 7000, "above": 5000, "held": 3000, "held_fixed": 3000}


def init(device):
    from telepix.cp4_policy import ACTRunner
    from telepix.phase2.cp6_train import load_policy
    import torch

    torch.set_num_threads(1)
    global runners
    runners = {}
    for arm in ("base", "recovery"):
        policy, info = load_policy(JOB/arm/"step_300000.pt", device)
        check(policy.cp4_run["arm"] == arm and policy.cp4_run["updates"] == 300000, "Wrong model")
        runners[arm] = ACTRunner(policy, info, execute=4)


def duplicate(parent):
    sim = copy.copy(parent)
    sim.data = copy.copy(parent.data)
    sim.judge = copy.deepcopy(parent.judge, {id(parent.model): parent.model})
    sim.limiter = copy.deepcopy(parent.limiter)
    sim.telemetry = []
    check(sim.data.model is parent.model and recorder.signature(sim.data) == recorder.signature(parent.data),
          "Changed integration state")
    return sim


def probe(parent, renderer, arm, stage, pid, rgb):
    sim = duplicate(parent)
    runner = runners[arm]
    runner.reset()
    cmds, queries, delta = [], 0, 0
    while not sim.done and sim.ms - parent.ms < HORIZON[stage]:
        frame = images(renderer, sim.data) if runner.needs_images else None
        if frame is not None:
            queries += 1
            if queries == 1:
                delta = max(int(np.max(np.abs(frame[k].astype(int) - rgb[k]))) for k in rgb)
                check(delta <= 1, "Unexpected handover image")
        request = runner.step(sim.observe(), frame)
        if stage == "held_fixed":
            request = request.copy()
            request[6] = SOLAR.grip
        goal = sim.advance(request)
        check(goal is not None, "Invalid policy request")
        cmds.append(goal[6])
        if "hold" in sim.judge.events_ms:
            break
    z = np.asarray(sim.telemetry)
    r = sim.judge.summary()
    events = r["events_ms"]
    # Count contacts in the continuation only. 'held' already has a valid grasp at the fork.
    h = z[:,11]-z[:,14]
    offset = np.abs(z[:,9:11]-z[:,12:14])
    first = np.flatnonzero((h <= 10) | (z[:,16] > 0))
    i = first[0] if first.size else int(h.argmin())
    return dict(stage=stage, arm=arm, placement_id=pid, start_ms=parent.ms, duration_ms=len(z),
                queries=queries, first_rgb_delta=delta, terminal=r["failure"] or ("hold" if "hold" in events else "horizon"),
                detail=r["detail"], contact=int(z[:,16].any()), grasp=int("grasp" in events),
                liftoff=int("liftoff" in events), lift=int("lift" in events), hold=int("hold" in events),
                peak_mm=r["peak_lift_mm"], min_h_mm=float(h.min()), low=int(h.min() <= 10),
                x_at_low_or_contact_mm=offset[i,0], y_at_low_or_contact_mm=offset[i,1],
                gap_at_low_or_contact_mm=z[i,1], first_cmd=cmds[0], min_cmd=min(cmds), max_cmd=max(cmds),
                last_cmd=cmds[-1])


def run(row):
    pid = row["placement_id"]
    check(row["variant"] == "original" and pid.startswith("train_"), "Train originals only")
    results = []
    for failure in (True, False):
        folder = PARENTS/"raw"/row["parent_id"] if failure else NORMALS/"raw"/pid
        meta, t = recorder.load(folder)
        check(meta["split"] == "train" and meta["placement_id"] == pid and meta["xy_um"] == row["xy_um"]
              and meta["success"] == (not failure), "Wrong source")
        parent = recorder.create(meta)
        starts = [(row["branch_ms"], "failure")] if failure else [(2300, "above"), (4500, "held")]
        with mj.Renderer(parent.model, 240, 320) as renderer:
            for ms, start in starts:
                check(ms in t["query_ms"], "Off-grid start")
                if failure:
                    check(digest(folder/"audit.json") == row["parent_sha256"], "Parent changed")
                    replay._prefix(parent, t, ms//50)
                    check(recorder.signature(parent.data) == row["handover_signature"], "Wrong handover")
                else:
                    for k in range(parent.ms//50, ms//50):
                        parent.advance(t["request"][k])
                    replay._at(parent, t, ms//50)
                    check(t["phase"][ms//50] == ("descend" if start=="above" else "grasp"), "Wrong phase")
                check(("grasp" in parent.judge.events_ms) == (start=="held"), "Unexpected grasp")
                i, = np.flatnonzero(t["rgb_ms"] == ms)
                rgb = {k: np.load(folder/(k+".npy"), mmap_mode="r")[i].copy() for k in ("external","wrist")}
                for stage in ([start,"held_fixed"] if start == "held" else [start]):
                    for arm in runners:
                        results.append(probe(parent, renderer, arm, stage, pid, rgb))
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    rows = [r for r in records(VIEW/"physical.jsonl") if r["variant"] == "original"]
    check(len({r["placement_id"] for r in rows}) == len(rows) == 40, "Wrong cohort")
    OUT.mkdir(parents=True, exist_ok=True)
    temp = OUT/"handovers.csv.part"
    t0 = time.monotonic()
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=init, initargs=(args.device,)) as pool, temp.open("w") as f:
        for i, trials in enumerate(pool.map(run, rows), 1):
            if i == 1:
                writer = csv.DictWriter(f, fieldnames=list(trials[0]))
                writer.writeheader()
            writer.writerows(trials)
            f.flush()
            print(i, rows[i-1]["placement_id"], f"{time.monotonic()-t0:.1f}s", flush=True)
    temp.replace(OUT/"handovers.csv")
