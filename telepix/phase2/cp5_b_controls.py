"""Open-loop 2 × 2 arm/grip comparison at two airborne B observations.

Replay recorded pre-limiter requests. Censor all variants at each original
terminal tick (or the next query, whichever is first). A surviving prefix is
right-censored, with no task-success label or eligibility for training.
"""
from itertools import islice, product
from pathlib import Path

import mujoco as mj
import numpy as np

from ..control import STEPS, interpolate
from ..cp3_raw import check, digest
from ..robot import step
from .cp5_sources import PARENTS, ROOT, read_candidates, restore_candidate
from .placements import freeze, read
from .recorder import load, signature

MS = 4500
SOURCES = ("act", "expert")
OUT = ROOT / "diagnostics/b_controls.json"


def _run(row, inputs, arm, grip, stop, handover):
    sim = restore_candidate(row, MS)
    check(signature(sim.data) == handover and "liftoff" in sim.judge.events_ms
          and "hold" not in sim.judge.events_ms, "Expected a live airborne handover")
    before = sim.limiter.limited
    stand, board = (sim.model.geom(k).id for k in ("support", "pcb"))
    stand_ms = None
    durations = []
    for i, t in enumerate(range(MS, stop, STEPS)):
        check(sim.ms == t and not sim.done, "Changed prefix clock")
        a, g = inputs[arm], inputs[grip]
        request = np.r_[a["request"][i, :6], g["request"][i, 6]]
        expected = np.r_[a["action"][i, :6], g["action"][i, 6]]
        prev = sim.limiter.applied
        goal = sim.limiter.apply(request)
        check(np.array_equal(goal, expected), "Mixed requests changed applied goals")
        # Exactly the runner's 1 ms loop, including the *original* 50 ms
        # interpolation rate when the final command is censored mid-interval.
        stream = interpolate(prev[:6], goal[:6], prev[6], goal[6])
        for args in islice(stream, stop-t):
            step(sim.model, sim.data, *args)
            mj.mj_forward(sim.model, sim.data)
            sim.ms += 1
            sim.judge.update(sim.data)
            sim.telemetry.append(sim.judge.telemetry())
            if stand_ms is None and any(set(c.geom) == {stand, board} for c in sim.data.contact):
                stand_ms = sim.ms
            if sim.done:
                break
        durations.append(sim.ms-t)
        if sim.done:
            break
    z = np.asarray(sim.telemetry[MS:])
    check(len(z) == sim.ms-MS and sim.ms <= stop and not sim.judge.success, "Invalid endpoint")
    # Do not call finish() on a nonterminal, censored prefix.
    failure = sim.judge.failure
    check(failure or sim.ms == stop, "Unexplained early stop")
    if arm == grip:
        check(sim.ms == stop and np.array_equal(z, inputs[arm]["telemetry"][:len(z)]),
              "Pure control does not match its native 1 kHz record")
        check(failure == (row["failure"] if arm == "act" else None), "Wrong pure control result")
    loads = np.min(z[:, 2:4], axis=0)
    return dict(arm=arm, grip=grip, elapsed_ms=sim.ms, observed_ms=len(z),
                executed_ms=durations, limited_delta=sim.limiter.limited-before,
                failure=failure, detail=sim.judge.detail,
                original_failure_recurred=failure == row["failure"], right_censored=not failure,
                minimum_left_N=float(loads[0]), minimum_right_N=float(loads[1]),
                minimum_bilateral_N=float(min(loads)), endpoint_bilateral_N=float(min(z[-1, 2:4])),
                stand_recontact_ms=stand_ms, peak_stand_load_N=float(max(z[:, 15])),
                max_slip_mm=float(max(z[:, 5])), minimum_lift_mm=float(min(z[:, 7])),
                endpoint_lift_mm=float(z[-1, 7]), endpoint_signature=signature(sim.data))


def study(row):
    pid = row["placement_id"]
    eid = f"B_{pid}_{MS}"
    path = ROOT / "branches" / eid
    parent, act = load(PARENTS / "raw" / row["parent_id"])
    expert, correction = load(path)
    ref = read(ROOT / "attempts" / (eid+".json"))
    check(ref["source"] == digest(path / "audit.json") and ref["native_replay"]
          and expert["parent_sha256"] == row["parent_sha256"] and expert["branch_ms"] == MS
          and expert["success"] and ref["window"]["stage"] == "airborne", "Wrong teacher")
    stop = min(MS+200, parent["elapsed_ms"])
    check(MS < stop == row["elapsed_ms"], "This study expects an observed failure by 200 ms")
    inputs = {}
    for key, trace in (("act", act), ("expert", correction)):
        i = int(np.flatnonzero(trace["ms"] == MS)[0])
        j = int(np.searchsorted(trace["ms"], stop))
        check(np.array_equal(trace["ms"][i:j], np.arange(MS, stop, STEPS))
              and trace["signature"][i] == expert["handover_signature"], "Mismatched timestamps")
        inputs[key] = dict(request=trace["request"][i:j], action=trace["action"][i:j],
                           telemetry=trace["telemetry"][MS-trace["ms"][0]:stop-trace["ms"][0]])
    results = [_run(row, inputs, arm, grip, stop, expert["handover_signature"])
               for arm, grip in product(SOURCES, repeat=2)]
    return dict(placement_id=pid, original_failure=parent["failure"], handover_ms=MS,
                stop_ms=stop, horizon_ms=stop-MS, parent_sha256=row["parent_sha256"],
                branch_id=eid, branch_sha256=ref["source"], signature=expert["handover_signature"],
                results=results)


def main():
    rows = [row for row in read_candidates() if row["kind"] == "B"
            and any(w["stage"] == "airborne" and w["ms"] == MS for w in row["windows"])]
    check([r["placement_id"] for r in rows] == ["train_03_00", "train_23_00"], "Unexpected cohort")
    cases = [study(r) for r in rows]
    freeze(OUT, dict(version=1, script_sha256=digest(Path(__file__)), query_interval_ms=200,
                     endpoint="(handover, original failure tick] or earlier terminal event",
                     interpretation="Right-censored runs establish survival only through the "
                                    "observed horizon. No success or training label.",
                     controls="Mixed stored requests through native limiter. Applied targets "
                              "match the recorded arm and grip. Pure control telemetry matched.",
                     cases=cases))
    for case in cases:
        for r in case["results"]:
            print(case["placement_id"], r["arm"], r["grip"], r["failure"], r["observed_ms"],
                  r["minimum_bilateral_N"], r["stand_recontact_ms"], r["max_slip_mm"])


if __name__ == "__main__":
    main()
