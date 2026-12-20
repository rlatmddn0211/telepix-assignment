"""Read-only diagnostics on every CP4/CP6 final-policy bilateral-load loss.

From the project root run MUJOCO_GL=egl .venv/bin/python -m tools.phase2_cp6_grip_replay.
A fresh MuJoCo reset reproduces each complete failed trial before two matched
open-loop replays. Report retention through the original terminal millisecond
only. The grasp event and last query are known retrospectively, so these are
diagnostic interventions and do not measure autonomous assembly success.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path

import numpy as np

from telepix.control import STEPS
from telepix.cp3_raw import check, digest
from telepix.phase2.bench import SOLAR
from telepix.phase2.cp5_sources import CHECKPOINT, JOB as CP4
from telepix.phase2.judge import TELEMETRY
from telepix.phase2.placements import read
from telepix.phase2.recorder import create, load
from telepix.phase2.replay import _prefix

JOB = Path("outputs/phase2/cp6/dual100k")
OUT = Path("results/phase2/cp6/diagnosis/grip_replay.csv")


def cases():
    for arm in ("cp4", "base", "recovery"):
        if arm == "cp4":
            path, sha = CP4/"eval/200000", CHECKPOINT
        else:
            path = JOB/"eval"/arm/"300000"
            sha = read(JOB/arm/"finished.json")["sha256"]
        for split, n in (("val20", 20), ("train50", 50)):
            folder = path/split
            config = read(folder/"config.json")
            summary = read(folder/"summary.json")
            check(config["checkpoint"] == sha and config["execute"] == 4 and not config["recover"]
                  and config["subset"] == split and len(set(config["placements"])) == n,
                  "Unexpected evaluation configuration")
            slips = 0
            for pid in config["placements"]:
                raw = folder/"raw"/("act_" + pid)
                meta = read(raw/"trial.json")
                check(meta["policy"] == config and meta["placement_id"] == pid, "Unpaired case")
                if meta["failure"] == "slip":
                    slips += 1
                    yield arm, split, raw
            check(slips == summary["reasons"].get("slip", 0), "Incomplete slip cohort")


def intervene(meta, trace, start, commands):
    """Leave arm requests, limiter and all physics intact, and change only closure."""
    sim = create(meta)
    _prefix(sim, trace, start)
    check(not sim.done and start + len(commands) == len(trace["request"]), "Invalid intervention")
    for i, g in enumerate(commands, start):
        request = trace["request"][i].copy()
        request[6] = g
        applied = sim.advance(request)
        check(applied is not None and np.array_equal(applied[:6], trace["action"][i, :6])
              and applied[6] == g, "Different applied arm target or clipped closure")
        if sim.done:
            break
    # advance integrates a full 50 ms command unless stopped by the judge.
    # Discard any extra ticks after the original failure.
    end = meta["elapsed_ms"]
    z = np.asarray(sim.telemetry)[:end]
    fault = sim.judge.failure if sim.ms <= end else None
    ok = len(z) == end and not fault and np.all(z[meta["events_ms"]["grasp"]-1:, 2:4] > 0)
    return dict(retained=bool(ok), end_ms=len(z), fault=fault or "",
                left_N=z[-1, 2], right_N=z[-1, 3], slip_mm=z[-1, 5], lift_mm=z[-1, 7])


def diagnose(job):
    arm, split, folder = job
    meta, trace = load(folder)
    e = meta["events_ms"]
    check(tuple(trace["telemetry_columns"]) == TELEMETRY and meta["case"]["grip"] == SOLAR.grip
          and meta["detail"].endswith("lost bilateral load before seating")
          and "grasp" in e and "liftoff" in e and "seat" not in e, "Wrong failure subtype")
    sim = create(meta)
    _prefix(sim, trace, len(trace["request"]))
    native = sim.finish()
    check(all(native[k] == meta[k] for k in ("failure", "detail", "events_ms", "elapsed_ms",
                                              "limiter", "max_slip_mm", "max_tilt_deg")),
          "Native replay does not reproduce failure")

    n = len(trace["request"])
    # First available 20 Hz command boundary at or after the verified grasp.
    i = (e["grasp"] + STEPS - 1)//STEPS
    t = int(trace["query_ms"][-1])
    j = t//STEPS
    chunk = trace["chunk"]
    check(trace["query_ms"][-2] == t - 4*STEPS and i <= j < n <= j+4
          and np.array_equal(trace["request"][j:], chunk[-1, :n-j]), "Changed ACT chunk schedule")
    held = intervene(meta, trace, i, np.full(n-i, SOLAR.grip))
    # The previous prediction covered these same future times. Replace only
    # the gripper entries of the last executed chunk with those older values.
    prior = chunk[-2, 4:4+n-j, 6]
    overlap = intervene(meta, trace, j, prior)
    z = trace["telemetry"]
    row = dict(arm=arm, subset=split, placement_id=meta["placement_id"],
               audit_sha256=digest(folder/"audit.json"), native_replay=True,
               grasp_ms=e["grasp"], liftoff_ms=e["liftoff"], original_end_ms=len(z),
               last_query_ms=t, ms_to_failure=len(z)-t,
               previous_action=trace["action"][j-1, 6], prior_prediction=prior[0],
               new_request=trace["request"][j, 6], applied=trace["action"][j, 6],
               gripper_limited=bool(trace["limited"][j:, 6].any()),
               before_min_pad_N=min(z[t-1, 2:4]), terminal_left_N=z[-1, 2], terminal_right_N=z[-1, 3],
               max_slip_mm=meta["max_slip_mm"], max_tilt_deg=meta["max_tilt_deg"],
               peak_lift_mm=meta["peak_lift_mm"], hold_start_ms=i*STEPS,
               hold_command=SOLAR.grip)
    for method, result in (("hold", held), ("prior", overlap)):
        row.update({method+"_"+k: v for k, v in result.items()})
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(diagnose, cases()))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(Counter((r["arm"], r["subset"], r["hold_retained"], r["prior_retained"]) for r in rows))


if __name__ == "__main__":
    main()
