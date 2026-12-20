"""Paired Y sensitivity after successful teacher braking and clearance.

Only the initial Y placement differs within each pair. We replay CP4 pre-limit
requests and actual CP5 expert requests until the grid observation. This is a
post-intervention control with a refitted held-out Y probe, never an approval.
"""
from concurrent.futures import ProcessPoolExecutor
from copy import copy
import json
from multiprocessing import get_context

import mujoco as mj
import numpy as np

from telepix.cp3_raw import CAMS, check, digest, write_json
from telepix.phase2 import cp5_observe as obs
from telepix.phase2.bench import SOURCE
from telepix.phase2.cp5_confirm import fit
from telepix.phase2.cp5_sources import CHECKPOINT, NORMALS, PARENTS, ROOT
from telepix.phase2.placements import read
from telepix.phase2.recorder import create, load
from telepix.phase2.replay import _prefix
from tools import cp5_y_pairs as paired
from tools.cp5_y_geometry import OUT, Wrist, ORIGINAL_SHA, DECISIONS

TIMING = OUT/"timing.json"
RESUME = OUT/"resume.json"


def fit_grid(pairs, records):
    observations, paths, groups, labels, folds = {}, {}, [], [], []
    for pair in pairs:
        pid = pair["placement_id"]
        for role in ("correction", "expert"):
            path = (ROOT/"branches"/records[pid]["id"] if role == "correction"
                    else NORMALS/"raw"/pid)
            ms = pair[role]["ms"]
            with np.load(path/"trace.npz") as f:
                j, = np.flatnonzero(f["rgb_ms"] == ms)
                i, = np.flatnonzero(f["ms"] == ms)
                observations[pid,role,ms] = (j, f["state"][i].astype("f4"))
            paths[pid,role] = path
            groups.append(pid)
            labels.append(obs.LABELS["A_y"].index(pair[role]["label"]))
            folds.append(pair["fold"])
    x = obs.encode(paths, observations, "cuda")
    models = {}
    for fold in range(5):
        train = np.array(folds) != fold
        models[fold] = fit([b[train] for b in x], np.array(groups)[train], np.array(labels)[train], 3)
    return models


def process(tasks, models):
    import torch
    from telepix.cp4_policy import ACTRunner
    from telepix.phase2.train import load_policy
    torch.set_num_threads(1)
    policy, info = load_policy(paired.POLICY, "cuda")
    act = ACTRunner(policy.requires_grad_(False), info, 4)
    wrist = Wrist()
    rows, audit = [], []
    for pair, row, baseline in tasks:
        pid, fold = pair["placement_id"], pair["fold"]
        predictor = models[fold]
        handover, stamp = row["branch_ms"], pair["correction"]["ms"]
        parent, branch = PARENTS/"raw"/row["parent_id"], ROOT/"branches"/row["id"]
        check(digest(parent/"audit.json") == row["parent_sha256"]
              and digest(branch/"audit.json") == row["source"], "Stale raw data")
        meta, orig = load(parent)
        child, t = load(branch)
        i = handover//50
        k = int(np.flatnonzero(t["phase"] == "center")[0])//4*4
        check(child["parent_sha256"] == row["parent_sha256"] and t["ms"][k] == stamp
              and t["rgb_ms"][k] == stamp == baseline["grid_ms"] and stamp == (i+k)*50
              and stamp in t["query_ms"] and handover in orig["query_ms"], "Stale grid")
        # First reproduce the actual board state and all integration signatures.
        sim = create(meta)
        _prefix(sim, orig, i)
        sim.telemetry.clear()
        _prefix(sim, t, k)
        check(not sim.done and "touch" not in sim.judge.events_ms, "Expected live approach")
        frame = {c:np.load(branch/(c+".npy"),mmap_mode="r")[k].copy() for c in CAMS}
        act.reset()
        act.step(sim.observe(), frame)
        pred = paired.classify(act, predictor, frame)
        check(pred == pair["correction"]["rgb_state"], "Changed grid probe")
        scratch = copy(sim.data)
        scratch.qpos[:6] = act.last_chunk[3,:6]
        mj.mj_fwdPosition(sim.model, scratch)
        raw = (scratch.site("tcp").xpos-sim.data.site("tcp").xpos)*1000
        err = float(np.max(abs(raw - baseline["raw_4th_mm"])))
        check(err <= .001, "Changed ACT request")
        # Stitch only the actual prefix. Child index zero replaces the
        # identical handover observation; ACT requests stop just before it.
        trace = {key: np.concatenate((orig[key][:i], t[key][:k+1]))
                 for key in ("tcp_m","state","velocity","prev_target")}
        trace["request"] = np.concatenate((orig["request"][:i], t["request"][:k]))
        check(np.array_equal(trace["state"][-1],sim.observe())
              and np.array_equal(trace["velocity"][-1],sim.limiter.velocity)
              and np.array_equal(trace["prev_target"][-1],sim.limiter.applied), "Stitch mismatch")
        audit.append(dict(placement_id=pid,grid_ms=stamp,handover_ms=handover,
                          parent_actions=i,child_actions=k,probe=pred,request_error_mm=err))
        for radius in paired.RANGES:
            base = dict(placement_id=pid, ms=stamp, radius=radius, fold=fold,
                        original_probe_error=pair["original_label"] != pair["original_prediction"],
                        grid_probe_error=pred != pair["correction"]["label"])
            if abs(t["tcp_m"][k,1]*1000-SOURCE[1])+radius > 10:
                rows.append(dict(base, skip="outside +/-10 mm"))
                continue
            ends = {name:paired.variant(meta,trace,stamp,dy,act,predictor,wrist)
                    for name,dy in (("minus",-radius),("plus",radius))}
            reason = next((r["skip"] for r in ends.values() if "skip" in r), None)
            rows.append(dict(base,skip=reason,**ends))
        print(pid, flush=True)
    return rows, audit


def main():
    original = read(DECISIONS)
    resume, timing = read(RESUME), read(TIMING)
    check(digest(DECISIONS) == ORIGINAL_SHA == timing["source_sha256"]
          and digest(paired.POLICY) == CHECKPOINT == resume["checkpoint"]
          and digest(ROOT/"physical.jsonl") == resume["source_sha256"] == original["physical_sha256"],
          "Wrong input version")
    records = {r["placement_id"]:r for r in map(json.loads, (ROOT/"physical.jsonl").read_text().splitlines())
               if r["kind"] == "A" and r["role"] == "recovery"}
    pairs = timing["grid"]["pairs"]
    baselines = {r["placement_id"]:r for r in resume["rows"]}
    check(len(records) == len(pairs) == 40 and set(records) == set(baselines)
          and all(original["folds"][p["placement_id"]] == p["fold"] for p in pairs), "Wrong cohort")
    tasks = [(p, records[p["placement_id"]], baselines[p["placement_id"]]) for p in pairs]
    models = fit_grid(pairs, records)
    with ProcessPoolExecutor(6, mp_context=get_context("spawn")) as pool:
        result = [pool.submit(process, tasks[i::6], models) for i in range(6)]
        runs = [r.result() for r in result]
    rows = sorted([r for trials, _ in runs for r in trials],key=lambda r:(r["placement_id"],r["radius"]))
    audit = sorted([r for _, items in runs for r in items], key=lambda r:r["placement_id"])
    check(len(rows)==80 and len({r["placement_id"] for r in audit})==40, "Missing trials")
    summary = paired.summarize(rows)
    write_json(OUT/"grid_paired.json", dict(analysis_only=True, optimizer_steps=0, approval=False,
               code_sha256=digest(__file__), variant_sha256=digest(paired.__file__),
               policy_sha256=CHECKPOINT, resume_sha256=digest(RESUME), timing_sha256=digest(TIMING),
               source_sha256=ORIGINAL_SHA, original_replay=audit, summary=summary,rows=rows))
    print(summary)


if __name__ == "__main__":
    main()
