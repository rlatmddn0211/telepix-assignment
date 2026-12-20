"""Generate and verify independent CP5 expert continuations at real ACT queries."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from ..control import STEPS, PlanError
from ..cp3_raw import CAMS, check, digest, write_json
from .cp5_plan import Expert, unchanged
from .cp5_sources import ROOT, PARENTS, read_candidates, restore_candidate
from .placements import freeze, read
from .recorder import capture, load, signature
from .runner import LIMIT_MS

PILOT = {"train_12_00", "train_20_01", "train_24_00", "train_15_00"}


def jsonlines(path, rows):
    text = "".join(json.dumps(r, sort_keys=True, allow_nan=False)+"\n" for r in rows)
    if path.exists():
        check(path.read_text() == text, f"Stale output {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".writing")
        tmp.write_text(text)
        tmp.replace(path)


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def plan_hash():
    return digest(Path(__file__).with_name("cp5_plan.py"))


def compare_first(source, folder, ms, parent, child):
    i, j = ms//STEPS, list(parent["rgb_ms"]).index(ms)
    check(child["ms"][0] == ms and np.array_equal(child["ms"][:-1], child["rgb_ms"]),
          "Lost the first observation or camera timing")
    for k in ("state", "qpos", "qvel", "velocity", "prev_target", "signature"):
        check(np.array_equal(parent[k][i], child[k][0]), f"Handover mismatch: {k}")
    diffs = {}
    for cam in CAMS:
        a = np.load(source / (cam+".npy"), mmap_mode="r")[j]
        b = np.load(folder / (cam+".npy"), mmap_mode="r")[0]
        diffs[cam] = int(abs(a.astype(int)-b).max())
    check(max(diffs.values()) <= 1, f"RGB diverged at handover {diffs}")
    return diffs


def span(kind, start, metrics, result):
    if kind == "C":
        stop = metrics["transfer_end_ms"]
    else:
        stop = result["events_ms"]["grasp" if kind == "A" else "hold"]
    check(start < stop <= result["elapsed_ms"], "Invalid correction interval")
    return (stop-start+STEPS-1)//STEPS


def rollout(row, window, rank):
    ms, name, kind = window["ms"], row["placement_id"], row["kind"]
    eid = f"{kind}_{name}_{ms}"
    folder = ROOT/"branches"/eid
    rec = dict(id=eid, kind=kind, group=row["group"], placement_id=name, xy_um=row["xy_um"],
               branch_ms=ms, parent_id=row["parent_id"], parent_sha256=row["parent_sha256"],
               role=window["role"], window=window, priority=rank, remaining_ms=LIMIT_MS-ms,
               planner_sha256=plan_hash())
    log = ROOT/"attempts"/(eid+".json")
    if log.exists():
        old = read(log)
        check(all(old[k] == v for k, v in rec.items()), "Attempt settings changed")
        if old["success"]:
            check(digest(folder/"audit.json") == old["source"], "Stale branch")
            load(folder)
        return old
    if not window["eligible"]:
        rec.update(success=False, failure="ineligible", detail=window["reason"], stage="handover")
        write_json(log, rec)
        return rec

    start = perf_counter()
    sim = restore_candidate(row, ms)
    source = PARENTS/"raw"/row["parent_id"]
    r, parent = load(source)
    expert = Expert(sim, kind)
    state_sig = signature(sim.data)
    rec.update(limited_before=expert.before, handover_signature=state_sig, metrics=expert.metrics)
    try:
        result = expert.run()
    except PlanError as exc:
        rec.update(success=False, failure=exc.code, detail=str(exc), stage=expert.stage,
                   elapsed_ms=sim.ms, events_ms=sim.judge.events_ms,
                   limited_after=sim.limiter.limited, terminal=sim.judge.telemetry()[:18].tolist(),
                   physics_seconds=perf_counter()-start)
        write_json(log, rec)
        return rec

    n = span(kind, ms, expert.metrics, result)
    expert.metrics["first_tcp_delta_mm"] = (sim.telemetry[ms+STEPS-1][9:12]
                                            - sim.telemetry[ms-1][9:12]).tolist()
    expert.metrics["suffix_ticks"] = sim.ms-ms
    meta = {k: r[k] for k in ("split", "placement_id", "xy_um", "case", "rail_mm",
            "error_mm", "fps", "physics_hz", "mujoco", "seed", "files_version", "limit_ms")}
    meta.update(id=eid, kind="cp5", branch_kind=kind, warmup_steps=0, branch_ms=ms,
                handover_signature=state_sig, parent_id=r["id"], parent_sha256=row["parent_sha256"],
                intervention_role=window["role"], correction_steps=n,
                limited_before=expert.before, planner_sha256=plan_hash())
    rec["physics_seconds"] = perf_counter()-start
    start = perf_counter()
    if not folder.exists():
        capture(folder, meta, restore_candidate(row, ms), expert.commands, render=True)
    stored, t = load(folder)
    check(stored == dict(meta, **result), "Changed outcome under independent replay")
    check(t["signature"][-1] == signature(sim.data) and np.array_equal(
          np.asarray(sim.telemetry[ms:]), t["telemetry"]), "1 kHz replay changed")
    check(np.array_equal(t["action"], t["request"]) and not t["limited"].any()
          and np.array_equal(t["action"], np.array([cmd for _, cmd in expert.commands]))
          and np.array_equal(t["phase"], [phase for phase, _ in expert.commands])
          and (t["executed_ms"] == STEPS).all(), "Clipped, partial or stale correction")
    diffs = compare_first(source, folder, ms, parent, t)
    rec.update(result, limited_after=sim.limiter.limited, native_replay=True,
               first_rgb_max_delta=diffs, stage=expert.stage, correction_steps=n,
               source=digest(folder/"audit.json"), render_replay_seconds=perf_counter()-start)
    write_json(log, rec)
    return rec


def run_row(row):
    items = []
    for i, window in enumerate(row["windows"]):
        trial = rollout(row, window, i)
        items.append(trial)
        print(trial["id"], trial["role"], trial["failure"] or "strict",
              trial.get("elapsed_ms"), trial.get("stage"), flush=True)
        # Compare both supported and post-liftoff interventions for B.
        if trial["success"] and row["kind"] != "B":
            break
    return items


def physical(rows, pilot, workers):
    if not pilot:
        report = read(ROOT/"pilot_replay.json")
        check(report["verification_sha256"] == digest(ROOT/"pilot"/"verification.json")
              and any(item["replay_passed"] and item["placement_id"] in PILOT
                      for item in report["episodes"]), "Pilot hasn't passed")
    subset = [r for r in rows if not pilot or r["placement_id"] in PILOT]
    with ProcessPoolExecutor(workers) as pool:
        blocks = list(pool.map(run_row, subset))
    selected = [next(x for x in b if x["success"]) for b in blocks if any(x["success"] for x in b)]
    jsonlines(ROOT/("pilot_attempts.jsonl" if pilot else "attempts.jsonl"),
              [x for b in blocks for x in b])
    jsonlines(ROOT/("pilot_physical.jsonl" if pilot else "physical.jsonl"), selected)
    print("Physical", len(selected), "of", len(subset), flush=True)

def inverse_replay(args):
    row, entry, dest, sha = args
    folder = ROOT/"branches"/entry["id"]
    meta, trace = load(folder)
    check(entry["source"] == digest(folder/"audit.json") and meta["parent_id"] == row["parent_id"]
          and meta["success"] and meta["parent_sha256"] == row["parent_sha256"]
          and meta["placement_id"] == row["placement_id"] and meta["warmup_steps"] == 0
          and meta["planner_sha256"] == plan_hash(), "Mismatched correction for readback")
    p = ROOT/dest/"readback"/(meta["id"]+".npy")
    check(digest(p) == sha, "Readback changed")
    a = np.load(p, allow_pickle=False)
    check(a.shape == trace["action"].shape and a.dtype == np.float32, "Wrong inverse shape")
    err = float(np.max(abs(a-trace["action"])))
    check(err <= 5e-7, f"Readback outside tolerance {err}")
    sim = restore_candidate(row, meta["branch_ms"])
    check(signature(sim.data) == meta["handover_signature"], "Handover signature mismatch")
    before = sim.limiter.limited
    check(before == meta["limited_before"], "Limiter history changed")
    cause = None
    for cmd in a:
        if sim.done:
            cause = "early_stop"
            break
        try:
            unchanged(before, sim, cmd, sim.advance(cmd))
        except PlanError as exc:
            cause = exc.code
            break
    result = sim.finish()
    passed = (cause is None and result["success"] and sim.ms == meta["elapsed_ms"]
              and sim.limiter.limited == before and result["strict_ms"] >= 1000)
    return dict(id=meta["id"], placement_id=meta["placement_id"], parent_id=meta["parent_id"],
                readback_sha256=sha, replay_passed=passed, max_error=err, failure_detail=cause,
                native_sha256=entry["source"], limited_before=before,
                limited_after=sim.limiter.limited, **result)


def replay_all(rows, dest, workers):
    start = perf_counter()
    sources = {r["placement_id"]: r for r in rows}
    report = ROOT/dest/"verification.json"
    ver = read(report)
    check(ver["passed"] and ver["optimizer_steps"] == 0, "Missing export verification")
    entries = read(ROOT/dest/"cp3.json")["episodes"]
    check(len({r["placement_id"] for r in entries}) == len(entries) > 0, "Duplicate parent")
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(inverse_replay, [
            (sources[r["placement_id"]], r, dest, ver["readback_sha256"][r["id"]+".npy"])
            for r in entries]))
    freeze(ROOT/(dest+"_replay.json"), dict(episodes=results, verification_sha256=digest(report)))
    print("Readback", sum(r["replay_passed"] for r in results), "of", len(results),
          "seconds", round(perf_counter()-start, 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pilot", "all", "inverse"))
    parser.add_argument("--dest", choices=("pilot", "lerobot", "diagnostic"), default="lerobot")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    rows = read_candidates()
    if args.mode == "inverse":
        replay_all(rows, args.dest, args.workers)
    else:
        physical(rows, args.mode == "pilot", args.workers)


if __name__ == "__main__":
    main()
