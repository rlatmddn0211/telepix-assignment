"""Frozen 200K ACT for one 200 ms queue at the first A3 alignment query.

The robot has already been stopped and raised by the teacher. Compare the
queued commands, limited goals, measured displacement and continuous teacher
trajectory, without changing any CP5 admission criteria or fitting a policy.
"""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import copy
import json
from multiprocessing import get_context
from statistics import median

import mujoco as mj
import numpy as np

from telepix.control import STEPS
from telepix.cp3_raw import CAMS, check, digest
from telepix.phase2 import cp5_a_collect as collect
from telepix.phase2.cp5_a_plan import ALIGNED_MM, HIGH, HIGH_TOL_MM, QUERY_STEPS
from telepix.phase2.cp5_branches import records
from telepix.phase2.cp5_observe import signed
from telepix.phase2.cp5_sources import CHECKPOINT, JOB, PARENTS
from telepix.phase2.placements import freeze, read
from telepix.phase2.recorder import load
from telepix.phase2.replay import _prefix

ROOT = collect.ROOT
POLICY = JOB / "train50/epoch_234.pt"
DURATION = QUERY_STEPS * STEPS
MODES = ("requested", "applied", "measured", "teacher")


def outcome(at, tcp, board, trace=None):
    """All XYZ are in mm. Positive residuals require positive motion.

    X/Y are relative to the board. Z is relative to the constant alignment
    height. Report the true TCP height above the board separately.
    """
    delta = tcp - at[9:12]
    initial = at[12:14] - at[9:11]
    residual = np.r_[board[:2] - tcp[:2], HIGH - tcp[2]]
    out = dict(delta_mm=delta.tolist(), residual_mm=residual.tolist(),
               height_mm=float(tcp[2]-board[2]),
               reduced_y=bool(abs(residual[1]) < abs(initial[1])),
               reduced_x=bool(abs(residual[0]) < abs(initial[0])),
               reduced_xy=bool(np.linalg.norm(residual[:2]) < np.linalg.norm(initial)),
               same_direction_y=bool(delta[1]*initial[1] > 0),
               within_y=bool(abs(residual[1]) <= ALIGNED_MM),
               within_xy=bool(max(abs(residual[:2])) <= ALIGNED_MM),
               below=bool(tcp[2] < HIGH - HIGH_TOL_MM))
    if trace is not None:
        below = trace[:, 11] < HIGH - HIGH_TOL_MM
        xy_ok = np.max(abs(trace[:, 12:14] - trace[:, 9:11]), axis=1) <= ALIGNED_MM
        out.update(held_y=bool(np.all(np.abs(trace[:, 13]-trace[:, 10]) <= ALIGNED_MM)),
                   ever_below=bool(below.any()),
                   below_while_misaligned=bool(np.any(below & ~xy_ok)),
                   min_height_mm=float(np.min(trace[:, 11] - trace[:, 14])))
    return out


def predict(row, job, runner, source):
    folder = ROOT / "branches" / row["id"]
    check(digest(folder/"audit.json") == row["source"], "Incorrect branch hash")
    meta, t = load(folder)
    i = collect.check_alignment(job, t)
    start = int(t["ms"][i])
    check(i == row["align_index"] and t["rgb_ms"][i] == start
          and meta["success"] and meta["checkpoint"] == CHECKPOINT
          and all(meta[k] == row[k] == v for k, v in job.items() if k != "reference"),
          "Incorrect alignment observation or source")
    sim = collect.prefix(*source, job)
    sim.telemetry.clear()
    _prefix(sim, t, i)
    check(not sim.done and "touch" not in sim.judge.events_ms
          and sim.ms == start and not sim.limiter.velocity.any(),
          "Expected a braked, contact-free query")
    at = sim.judge.telemetry()
    frames = {cam:np.load(folder/(cam+".npy"), mmap_mode="r")[i].copy() for cam in CAMS}
    runner.reset()
    first = runner.step(sim.observe(), frames)
    scratch = copy(sim.data)

    def fk(command):
        scratch.qpos[:6] = command[:6]
        mj.mj_fwdPosition(sim.model, scratch)
        return outcome(at, scratch.site("tcp").xpos*1000., at[12:15])

    requested = fk(runner.last_chunk[QUERY_STEPS-1])
    before = sim.limiter.limited
    sim.telemetry.clear()
    for step in range(QUERY_STEPS):
        if sim.done:
            break
        sim.advance(first if step == 0 else runner.step(sim.observe()))
    elapsed = sim.ms-start
    full = elapsed == DURATION
    check(runner.queries == 1 and len(sim.telemetry) == elapsed
          and (full or sim.done), "Unexpected ACT query or clock")
    end = sim.judge.telemetry()
    teacher = t["telemetry"][i*STEPS:i*STEPS+DURATION]
    check(len(teacher) == DURATION and teacher[-1, 0] == start+DURATION,
          "Incomplete teacher window")
    moves = dict(requested=requested, applied=fk(sim.limiter.applied) if full else None,
                 measured=outcome(at, end[9:12], end[12:15],
                                  np.asarray(sim.telemetry)) if elapsed else None,
                 teacher=outcome(at, teacher[-1, 9:12], teacher[-1, 12:15], teacher))
    values = {k:row[k] for k in ("id", "placement_id", "variant", "radius_mm", "fold", "xy_um")}
    values.update(ms=start, phase=str(t["phase"][i]), elapsed_ms=elapsed,
                  required_mm=[*map(float, at[12:14]-at[9:11]), float(HIGH-at[11])],
                  y_label=signed(at[13]-at[10]), gap_mm=float(at[1]),
                  final_gap_mm=float(end[1]), height_mm=float(at[11]-at[14]),
                  limited=sim.limiter.limited-before, touched="touch" in sim.judge.events_ms,
                  failure="invalid" if sim.invalid else sim.judge.failure,
                  complete=full, **moves)
    return values


def batch(tasks):
    import torch
    from telepix.cp4_policy import ACTRunner
    from telepix.phase2.train import load_policy
    torch.set_num_threads(1)
    policy, info = load_policy(POLICY, "cuda")
    act = ACTRunner(policy.requires_grad_(False), info, QUERY_STEPS)
    check(not act.history, "New history channels require prefix replay for the policy")
    trials = []
    last_parent = None
    for row, job in tasks:
        if last_parent != job["parent_id"]:
            last_parent = job["parent_id"]
            parent = PARENTS / "raw" / last_parent
            check(digest(parent / "audit.json") == job["parent_sha256"], "Wrong parent")
            source = load(parent)
        trials.append(predict(row, job, act, source))
        if len(trials) % 10 == 0:
            print("Processed", row["id"], flush=True)
    return trials


def single(rows):
    complete = [r for r in rows if r["complete"]]
    out = dict(n=len(rows), complete=len(complete), failed=sum(bool(r["failure"]) for r in rows),
               any_limited=sum(r["limited"] > 0 for r in rows))
    if not complete:
        return out
    for mode in MODES:
        moves = [r[mode] for r in complete]
        counts = {k:sum(m[k] for m in moves)
                  for k in ("reduced_y", "reduced_x", "reduced_xy", "within_y", "within_xy",
                            "below", "held_y", "ever_below", "below_while_misaligned")
                  if k in moves[0]}
        counts.update(direction_n=sum(r["y_label"] != "nominal" for r in complete),
                      correct_direction=sum(r[mode]["same_direction_y"] for r in complete
                                            if r["y_label"] != "nominal"),
                      median_abs_residual_mm=[median(abs(m["residual_mm"][j]) for m in moves)
                                              for j in range(3)],
                      median_delta_z_mm=median(m["delta_mm"][2] for m in moves))
        out[mode] = counts
    return out


def pairs(rows):
    by_location = defaultdict(dict)
    for row in rows:
        s = row["variant"]
        g = by_location[row["placement_id"]]
        check(s in ("minus", "plus") and s == row["y_label"] and s not in g,
              "Duplicate variant or incorrect sign")
        g[s] = row
    complete = [(g["minus"], g["plus"]) for g in by_location.values()
                if len(g) == 2 and all(r["complete"] for r in g.values())]
    out = dict(available=len(by_location), complete=len(complete))
    for mode in MODES:
        values = [(a[mode], b[mode]) for a,b in complete]
        counts = {f"both_{k}": sum(a[k] and b[k] for a,b in values)
                  for k in ("reduced_y", "reduced_xy", "within_y", "same_direction_y")}
        changes = [b["delta_mm"][1] - a["delta_mm"][1] for a,b in values]
        counts.update(increasing=sum(v > 0 for v in changes),
                      median_y_difference_mm=median(changes) if changes else None)
        out[mode] = counts
    out["lost_after_limiter"] = [a["placement_id"] for a,b in complete
        if all(r["requested"]["reduced_y"] for r in (a,b))
        and not all(r["applied"]["reduced_y"] for r in (a,b))]
    return out


def summarize(rows):
    original = [r for r in rows if r["variant"] == "original"]
    return dict(original=single(original),
                by_y={k:single([r for r in original if r["y_label"] == k])
                      for k in ("minus", "nominal", "plus")},
                center=single([r for r in rows if r["variant"] == "center"]),
                pairs={str(m):pairs([r for r in rows if r["radius_mm"] == m])
                       for m in collect.RADII})


def main():
    check(digest(POLICY) == CHECKPOINT and read(ROOT/"protocol.json") == collect.protocol(),
          "Stale policy or protocol")
    design = records(ROOT/"design.jsonl")
    jobs = {j["id"]:j for j in design}
    parents = {p["placement_id"]:p for p in collect.sources()}
    for job in design:
        parent = parents[job["placement_id"]]
        check(all(job[k] == parent[k] for k in ("branch_ms", "parent_id", "parent_sha256", "fold"))
              and job["original_signature"] == parent["handover_signature"]
              and (job["variant"] != "original" or job["xy_um"] == parent["xy_um"]),
              "Not an original CP5 training prefix")
    physical = records(ROOT/"physical.jsonl")
    attempts = records(ROOT/"attempts.jsonl")
    check(len(jobs) == len(design) == len(attempts) and {x["id"] for x in attempts} == set(jobs)
          and physical == [r for r in attempts if r["success"] and r["replay_passed"]]
          and len({r["placement_id"] for r in physical if r["variant"] == "original"}) == 40,
          "Missing or duplicate trials")
    tasks = [(r, jobs[r["id"]]) for r in physical]
    n = 6
    with ProcessPoolExecutor(n, mp_context=get_context("spawn")) as pool:
        parts = [tasks[i*len(tasks)//n:(i+1)*len(tasks)//n] for i in range(n)]
        trials = list(pool.map(batch, parts))
    rows = [r for block in trials for r in block]
    summary = summarize(rows)
    freeze(ROOT/"act.json", dict(analysis_only=True, optimizer_steps=0, training_eligible=False,
           approval=False,
           checkpoint=CHECKPOINT, code_sha256=digest(__file__),
           evidence={k:digest(ROOT/k) for k in ("design.jsonl", "protocol.json", "physical.jsonl",
                                               "attempts.jsonl")},
           description="A3 first 200 ms only. Summaries require complete windows. "
                       "Delta XYZ relative to starting TCP. Residual XY board minus TCP, "
                       "Z high plane minus TCP. Requested and applied use FK at step 4. "
                       "Teacher and measured use simultaneous actual board. "
                       "Partial ACT samples end at termination.",
           aligned_mm=ALIGNED_MM, high_mm=HIGH, high_tolerance_mm=HIGH_TOL_MM,
           designed=len(jobs), evaluated=len(rows), summary=summary, rows=rows))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

