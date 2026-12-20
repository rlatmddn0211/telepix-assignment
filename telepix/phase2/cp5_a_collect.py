"""Build phase-gated CP5 A continuations and controlled, unapproved Y variants.

Original handovers must reproduce the failing CP4 rollout. A synthetic
variant only reuses its *commands*, from a different initial Y. It is never
represented as an independent failure, original placement or ACT rollout.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

from ..control import PlanError, STEPS
from ..cp3_raw import check, digest, write_json
from . import cp5_a_plan as plan, cp5_sources as v1, recorder
from .bench import SOURCE
from .cp5_branches import compare_first, jsonlines, records, span
from .cp5_confirm import ORIGINAL_SHA
from .cp5_plan import unchanged
from .placements import freeze, read
from .replay import _prefix

ROOT = v1.ROOT.parent / "a_v2"
RADII = (.5, 1, 2, 4, 6, 8)
PILOT = ("train_12_00", "train_15_00", "train_20_01", "train_24_00")


def sources():
    """Pin the original threshold decision, code and 40 independent parents."""
    quality = read(v1.ROOT / "quality.json")
    for key, path in (("evidence", v1.ROOT), ("code", Path(__file__).parent)):
        check(all(digest(path / k) == sha for k, sha in quality[key].items()), "Changed CP5 v1")
    report = v1.ROOT / "diagnostics/observe/results.json"
    check(digest(report) == ORIGINAL_SHA and not quality["cp6_ready"], "Unexpected baseline")
    fold = read(report)["folds"]
    candidates = {r["placement_id"]: r for r in v1.read_candidates()}
    parents = []
    for r in records(v1.ROOT / "physical.jsonl"):
        if r["kind"] != "A":
            continue
        pid = r["placement_id"]
        c = candidates[pid]
        check(r["role"] == "recovery" and r["priority"] == 0 and r["window"] == c["windows"][0]
              and r["branch_ms"] == r["window"]["ms"] and r["window"]["eligible"]
              and all(c[k] == r[k] for k in ("kind", "xy_um", "parent_id", "parent_sha256")),
              "Not original first handover")
        keep = {k:r[k] for k in ("placement_id", "parent_id", "parent_sha256", "branch_ms",
                                 "handover_signature", "xy_um", "group")}
        parents.append(dict(keep, fold=fold[pid]))
    check(len({r["placement_id"] for r in parents}) == len(parents) == 40, "Missing parents")
    return parents


def prefix(meta, trace, job):
    i = job["branch_ms"] // STEPS
    original = job["variant"] == "original"
    check(meta["id"] == job["parent_id"] == "act_" + job["placement_id"]
          and meta["split"] == "train" and meta["kind"] == "policy" and not meta["success"]
          and job["branch_ms"] in trace["query_ms"] and trace["ms"][i] == job["branch_ms"]
          and meta["xy_um"][0] == job["xy_um"][0] and max(map(abs, job["xy_um"])) <= 10000,
          "Invalid source or location")
    sim = recorder.create(dict(meta, xy_um=job["xy_um"]))
    if original:
        check(meta["xy_um"] == job["xy_um"], "Moved original board")
        _prefix(sim, trace, i)
        check(recorder.signature(sim.data) == job["original_signature"], "Different parent state")
    else:
        for command in trace["request"][:i]:
            if sim.done or sim.advance(command) is None:
                raise PlanError("prefix_stop", "Counterfactual stopped before handover")
    if sim.done or "touch" in sim.judge.events_ms or sim.judge.telemetry()[15] <= 0:
        raise PlanError("prefix_contact", "Not supported and clear")
    if not (np.array_equal(sim.observe().astype("f4"), trace["state"][i].astype("f4"))
            and np.array_equal(sim.limiter.velocity, trace["velocity"][i])
            and np.array_equal(sim.limiter.applied, trace["prev_target"][i])
            and np.max(abs(sim.data.qvel[:6]-trace["qvel"][i, :6])) < 1e-7):
        raise PlanError("prefix_change", "Robot state no longer matches")
    return sim


def job_for(parent, variant, radius, y):
    pid = parent["placement_id"]
    original = variant == "original"
    settings = {k: parent[k] for k in ("placement_id", "group", "branch_ms", "parent_id",
                                        "parent_sha256", "fold")}
    tag = variant if radius == 0 else f"{variant}_{round(radius*1000)}"
    return dict(settings, id="A2_"+pid+"_"+tag, xy_um=[parent["xy_um"][0], int(y)],
                split="train" if original else "dev", role="recovery" if original else "synthetic",
                variant=variant, radius_mm=radius, original_signature=parent["handover_signature"])


def variants(parent, y_um):
    """Reject the whole radius when either sign would leave the workspace."""
    jobs = [job_for(parent, "original", 0, parent["xy_um"][1])]
    radii = [r for r in RADII if abs(y_um) + round(1000*r) <= 10000]
    if radii:
        jobs.append(job_for(parent, "center", 0, y_um))
        for r in radii:
            for sign, label in ((-1, "minus"), (1, "plus")):
                jobs.append(job_for(parent, label, r, y_um + sign*round(1000*r)))
    return jobs


def reference(parent):
    """Fix the design using prealignment only, before inspecting the outcome."""
    p = v1.PARENTS / "raw" / parent["parent_id"]
    meta, trace = recorder.load(p)
    sim = prefix(meta, trace, job_for(parent, "original", 0, parent["xy_um"][1]))
    expert = plan.StagedExpert(sim)
    expert.brake()
    row = expert.clearance()
    center = round((row[10] - SOURCE[1])*1000)
    state = dict(align_ms=sim.ms, align_state=sim.observe().astype("f4").tolist(),
                 align_target=sim.limiter.applied.tolist(), align_velocity=sim.limiter.velocity.tolist(),
                 align_joint_velocity=sim.data.qvel[:6].tolist(),
                 prefix_digest=sha256(np.array([a for _, a in expert.commands]).tobytes()).hexdigest())
    return [dict(job, reference=state) for job in variants(parent, center)]


def check_alignment(job, trace):
    ref = job["reference"]
    i = int(np.flatnonzero(np.isin(trace["phase"], plan.ALIGN_STAGES))[0])
    check(i % 4 == 0 and trace["ms"][i] == ref["align_ms"] and trace["ms"][i] in trace["query_ms"]
          and sha256(trace["action"][:i].tobytes()).hexdigest() == ref["prefix_digest"]
          and np.array_equal(trace["state"][i].astype("f4"), ref["align_state"])
          and np.array_equal(trace["velocity"][i], ref["align_velocity"])
          and np.array_equal(trace["prev_target"][i], ref["align_target"])
          and np.max(abs(trace["qvel"][i, :6]-ref["align_joint_velocity"])) < 1e-7,
          "Inconsistent pre-alignment history")
    if job["variant"] != "original":
        s = {"center": 0, "minus": -1, "plus": 1}[job["variant"]]
        z = trace["telemetry"][i*STEPS-1]
        check(abs(z[13] - z[10] - s*job["radius_mm"]) < .001, "Wrong Y contrast")
    return i


def inverse(actions, stats):
    """CP4's float32 normalization and inverse. Dataset checks this again with Torch."""
    mean = np.asarray(stats["mean"], dtype="f4")
    std = np.maximum(np.asarray(stats["std"], dtype="f4"), np.float32(1e-6))
    inv = (actions.astype("f4") - mean) / std * std + mean
    check(np.max(abs(inv-actions)) <= 5e-7, "Float32 round trip")
    return inv


def inverse_replay(job, meta, parent, trace, result, handover):
    inv = inverse(trace["action"], meta["policy"]["stats"]["action"])
    sim = prefix(meta, parent, job)
    check(recorder.signature(sim.data) == handover, "Different inverse start")
    before, failure = sim.limiter.limited, None
    try:
        for action in inv:
            if sim.done:
                failure = "early_stop"
                break
            unchanged(before, sim, action, sim.advance(action))
    except PlanError as e:
        failure = e.code
    rr = sim.finish()
    passed = (failure is None and rr["success"] and sim.ms == result["elapsed_ms"]
              and rr["max_verify_error_mm"] <= .05 and rr["strict_ms"] >= 1000
              and sim.limiter.limited == before)
    return dict(replay_passed=passed, readback_sha256=sha256(inv.tobytes()).hexdigest(),
                inverse_error=float(np.max(abs(inv-trace["action"]))), inverse=rr,
                inverse_failure=failure or rr["failure"])


def rollout(job):
    folder = ROOT / "branches" / job["id"]
    log = ROOT / "attempts" / (job["id"]+".json")
    base = {k:v for k,v in job.items() if k != "reference"}
    base.update(kind="A", planner_sha256=digest(plan.__file__), training_eligible=False)
    if log.exists():
        cached = read(log)
        check(all(cached[k] == v for k, v in base.items()), "Stale result")
        if cached["success"]:
            check(digest(folder/"audit.json") == cached["source"], "Stale audit")
            trial, saved = recorder.load(folder)
            check(trial["success"] and trial["handover_signature"] == cached["handover_signature"]
                  and cached["align_index"] == check_alignment(job, saved), "Stale branch")
        return cached
    source = v1.PARENTS / "raw" / job["parent_id"]
    check(digest(source / "audit.json") == job["parent_sha256"], "Wrong parent")
    meta, parent = recorder.load(source)
    expert = None
    try:
        sim = prefix(meta, parent, job)
        expert = plan.StagedExpert(sim)
        handover = recorder.signature(sim.data)
        result = expert.run()
    except PlanError as e:
        base.update(success=False, replay_passed=False, failure=e.code, detail=str(e),
                    stage=expert.stage if expert is not None else "prefix")
        freeze(log, base)
        return base
    check(result["success"] and result["max_verify_error_mm"] <= .05 and result["strict_ms"] >= 1000
          and result["elapsed_ms"] <= 18000, "Insufficient verification")
    n = span("A", job["branch_ms"], expert.metrics, result)
    original = job["variant"] == "original"
    trial = {k:meta[k] for k in ("case","rail_mm","error_mm","fps","physics_hz","mujoco",
                                   "seed","files_version","limit_ms")}
    trial.update(base, kind="cp5_a_v2", branch_kind="A", intervention_role=job["role"],
                 warmup_steps=0, correction_steps=n, handover_signature=handover,
                 limited_before=expert.before, checkpoint=v1.CHECKPOINT)
    if not folder.exists():
        recorder.capture(folder, trial, prefix(meta, parent, job), expert.commands, render=True)
    saved, trace = recorder.load(folder)
    check(saved == dict(trial, **result) and trace["signature"][0] == handover
          and trace["signature"][-1] == recorder.signature(sim.data)
          and np.array_equal(trace["telemetry"], sim.telemetry[job["branch_ms"]:])
          and np.array_equal(trace["action"], trace["request"]) and not trace["limited"].any()
          and np.array_equal(trace["action"], [c for _, c in expert.commands])
          and np.array_equal(trace["phase"], [p for p, _ in expert.commands])
          and np.array_equal(trace["rgb_ms"], trace["ms"][:-1])
          and np.all(trace["executed_ms"] == STEPS), "Divergent replay or clipped command")
    first = compare_first(source, folder, job["branch_ms"], parent, trace) if original else None
    align_index = check_alignment(job, trace)
    inverse_result = inverse_replay(job, meta, parent, trace, result, handover)
    base.update(result, **inverse_result, source=digest(folder/"audit.json"), metrics=expert.metrics,
                limited_before=expert.before, limited_after=sim.limiter.limited, native_replay=True,
                first_rgb_max_delta=first, correction_steps=n, handover_signature=handover,
                align_index=align_index, length=len(trace["action"]))
    freeze(log, base)
    return base


def protocol():
    return dict(version="a_v2", checkpoint=v1.CHECKPOINT, observer_v1=ORIGINAL_SHA,
                parent_sha256=digest(v1.ROOT/"physical.jsonl"),
                stats=read(v1.ROOT/"source.json")["stats"],
                code={k.name:digest(k) for k in (Path(__file__), Path(plan.__file__))},
                radii_mm=list(RADII), axis="world_y", fixed_x=True, units="mm",
                seed_fold="CP5 v1, same group for all siblings", pilot=list(PILOT),
                original_role="first eligible training failures only",
                synthetic_role="different initial Y with fixed commands, never a new ACT failure",
                limit_ms=18000, aligned_mm=plan.ALIGNED_MM, high_tolerance_mm=plan.HIGH_TOL_MM,
                coarse_mm=plan.COARSE_MM, minimum_gap_mm=plan.OPEN_MM,
                approval=False, training_eligible=False, optimizer_steps=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    parents = sources()
    rule = protocol()
    freeze(ROOT/"protocol.json", rule)
    with ProcessPoolExecutor(args.workers) as pool:
        groups = list(pool.map(reference, parents))
        jobs = [j for group in groups for j in group]
        check(len({j["id"] for j in jobs}) == len(jobs)
              and len({tuple(j["xy_um"]) for j in jobs}) == len(jobs), "Duplicate ID or XY")
        jsonlines(ROOT/"design.jsonl", jobs)
        pilot = [j for j in jobs if j["placement_id"] in PILOT and j["variant"] == "original"]
        first = list(pool.map(rollout, pilot))
        check(len(first) == len(PILOT) and all(x["replay_passed"] for x in first),
              "Original pilot did not pass")
        jsonlines(ROOT/"pilot.jsonl", first)
        print("Pilot native + inverse", len(first), flush=True)
        if args.pilot:
            return
        rest = [j for j in jobs if j not in pilot]
        rest.sort(key=lambda j: (j["variant"] != "original", j["radius_mm"], j["placement_id"]))
        output = list(first)
        for row in pool.map(rollout, rest):
            output.append(row)
            print(len(output), "/", len(jobs), row["id"], row["success"], row["replay_passed"],
                  row["failure"], row.get("inverse_failure"), flush=True)
    check(protocol() == rule, "Settings changed while collecting")
    output.sort(key=lambda r:r["id"])
    jsonlines(ROOT/"attempts.jsonl", output)
    jsonlines(ROOT/"physical.jsonl", [r for r in output if r["success"] and r["replay_passed"]])


if __name__ == "__main__":
    main()
