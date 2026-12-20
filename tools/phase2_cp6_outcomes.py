"""Read-only CP4/CP6 outcome analysis for the solar PCB validation and train banks.

Run from the repository root with .venv/bin/python -m tools.phase2_cp6_outcomes.
Geometry is measured from the 1 kHz log. Coordinates are TCP minus PCB center
in the world frame. margin_x_mm = (jaw opening - 83 mm)/2 - abs(dx_mm) is the
CP5 axis-aligned clearance estimate, not a contact detector. A terminal face
collision may register pad_contact without creating a judge touch event.
Approach statistics include the first physical touch, or the timeout tick.
Query snapshots precede the event, including at a 200 ms control boundary.
No test episodes are read. Empty cells denote events that did not occur.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path

import numpy as np

from telepix.cp3_raw import check, digest
from telepix.phase2.cp5_sources import a_signals
from telepix.phase2.judge import TELEMETRY
from telepix.phase2.placements import read
from telepix.phase2.recorder import create
from telepix.phase2.replay import _prefix


P = Path("outputs/phase2")
JOB = P / "cp6/dual100k"
OUT = Path("results/phase2/cp6/diagnosis/outcomes.csv")


def replay_premature(record, trace):
    """Exact maximum on-stand bilateral hold for pre-grasp liftoffs.

    Positive start_N is an imperfect proxy for the stand contact flag. Inspect
    the live judge after each original decision and verify the replay against
    all recorded measurements and integration states.
    """
    sim = create(record)
    assess = sim.judge._assess
    longest = 0

    def observe(sample):
        nonlocal longest
        assess(sample)
        longest = max(longest, sim.judge._grasp)

    sim.judge._assess = observe
    _prefix(sim, dict(trace), len(trace["request"]))
    result = sim.finish()
    check(longest < 100 and all(result[k] == record[k] for k in ("detail", "failure", "events_ms")),
          "Changed premature liftoff replay")
    return longest


def longest_run(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return int(np.diff(edges)[::2].max(initial=0))


def first(mask):
    ids = np.flatnonzero(mask)
    return int(ids[0]) if len(ids) else None


def mechanism(record):
    detail = record["detail"].split(": ", 1)[1] if record["detail"] else ""
    if record["failure"] == "collision" and "_pad" in detail and "pcb" in detail:
        return "pad_pcb_collision"
    if detail == "missing grasp" and record["elapsed_ms"] == record["limit_ms"]:
        return "grasp_timeout"
    if detail == "lifted without 100 ms of bilateral contact":
        return "premature_pickup"
    if detail == "lost bilateral load before seating":
        return "lost_bilateral_load"
    return record["failure"] or "success"


def measurements(record, t):
    z, q = t["telemetry"], t["query_ms"]
    check(tuple(t["telemetry_columns"]) == TELEMETRY and record["physics_hz"] == 1000
          and len(z) == record["elapsed_ms"] and np.array_equal(z[:, 0], np.arange(1, len(z)+1))
          and np.array_equal(q, np.arange(300, len(z), 200)), "Unexpected clock or telemetry")
    raw = z[:, 16] > 0
    touch = first(raw)
    stop = touch if touch is not None else len(z)-1
    x, y, h = (z[:, 9:12] - z[:, 12:15]).T
    gap = z[:, 1]
    margin = (gap - 83) / 2 - abs(x)
    approach = slice(299, stop+1)
    low = 299 + int(h[approach].argmin())
    q0 = None if touch is None else int(q[q < touch+1][-1])-1
    q1 = int(q[-1])-1
    near = first((np.arange(len(z)) >= 299) & (h <= 10))
    if near is not None and near > stop:
        near = None
    act = t["action"][:, 6]
    at_close = first(act >= .030)
    signals = a_signals(z, q)
    events = record["events_ms"]
    reason = mechanism(record)
    bilateral = (z[:, 2:4] > 0).all(axis=1)
    row = dict(failure=record["failure"], reason=reason, detail=record["detail"],
               elapsed_ms=len(z), raw_pad_touch=int(touch is not None),
               pad_contact_ticks_ms=int(raw.sum()), touch_event=int("touch" in events),
               early=int(bool(signals["early"])), clearance=int(bool(signals["clearance"])),
               max_closure_request=t["request"][:, 6].max(), max_closure_goal=act.max(),
               first_goal_ge_030_ms=None if at_close is None else int(t["ms"][at_close]),
               min_gap_mm=gap.min(), max_gap_mm=gap.max(),
               min_h_mm=h.min(), max_h_mm=h.max(), approach_min_gap_mm=gap[approach].min(),
               approach_max_h_mm=h[approach].max(), approach_min_h_mm=h[low],
               bilateral_load_longest_ms=longest_run(bilateral),
               premature_judge_max_ms=replay_premature(record, t) if reason == "premature_pickup" else None,
               raw_touch_since_query_ms=None if touch is None else touch-q0,
               terminal_since_query_ms=len(z)-1-q1, peak_lift_mm=record["peak_lift_mm"])
    for event in ("touch", "grasp", "liftoff", "lift", "hold", "transfer", "seat", "release", "strict"):
        row[event+"_ms"] = events.get(event)
    for prefix, i in (("h10", near), ("approach_low", low), ("pre_touch_query", q0),
                      ("raw_touch", touch), ("last_query", q1), ("terminal", len(z)-1)):
        row[prefix+"_ms"] = None if i is None else i+1
        for suffix, values in (("dx", x), ("dy", y), ("h", h), ("gap", gap), ("margin_x", margin)):
            row[f"{prefix}_{suffix}_mm"] = None if i is None else values[i]
    return {k: round(float(v), 7) if isinstance(v, np.floating) else v for k, v in row.items()}


def analyze(item):
    arm, step, subset, folder = item
    audit = read(folder / "audit.json")
    check(all(audit["files"][name] == digest(folder / name) for name in ("trial.json", "trace.npz")),
          f"Changed trace {folder}")
    r = read(folder / "trial.json")
    check(folder.name == "act_"+r["placement_id"] and r["kind"] == "policy"
          and r["policy"]["subset"] == subset and not r["policy"]["recover"]
          and r["policy"]["execute"] == 4 and r["split"] == subset.rstrip("0123456789"),
          f"Wrong evaluation {folder}")
    with np.load(folder / "trace.npz", allow_pickle=False) as trace:
        return dict(arm=arm, step=step, subset=subset, placement_id=r["placement_id"],
                    placement_x_um=r["xy_um"][0], placement_y_um=r["xy_um"][1],
                    **measurements(r, trace))


def main():
    report = read(JOB / "evaluation.json")
    check(report["completed"] == report["planned"] == 14 and not report["failed"]
          and len(report["cp4"]) == 2, "Incomplete CP6 comparison")
    jobs = []
    for e in report["cp4"] + report["results"]:
        arm, step, subset = e["arm"], e["step"], e["subset"]
        check(arm in ("cp4", "base", "recovery") and subset in ("val20", "train50"), "Unexpected bank")
        root = P / "cp4/act200k/eval" if arm == "cp4" else JOB / "eval" / arm
        folder = root / str(step) / subset
        cfg = read(folder / "config.json")
        check(cfg["checkpoint"] == e["sha256"] and len(set(cfg["placements"])) == e["attempts"],
              "Wrong checkpoint or duplicate placements")
        jobs.extend((arm, step, subset, folder / "raw" / ("act_"+n)) for n in cfg["placements"])
    check(len(jobs) == len(set(jobs)) == 410, "Incomplete sample")
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(analyze, jobs))
    for e in report["cp4"] + report["results"]:
        group = [r for r in rows if all(r[k] == e[k] for k in ("arm", "step", "subset"))]
        check(Counter(r["failure"] or "success" for r in group) == e["reasons"]
              and sum(r["touch_event"] for r in group) == e["reached"].get("touch", 0)
              and sum(r["grasp_ms"] is not None for r in group) == e["reached"].get("grasp", 0)
              and all(sum(r[k] for r in group) == e["diagnostics"][k] for k in ("early", "clearance")),
              "Outcome summary mismatch")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(OUT, len(rows), "rows")


if __name__ == "__main__":
    main()
