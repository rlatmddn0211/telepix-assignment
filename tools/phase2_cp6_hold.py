"""After an observed grasp, keep the closure command at the expert hold value.

Short simulation-only counterfactuals. The judge supplies the intervention time.
No labels are generated. These scores must never count as autonomous outcomes.
"""
from concurrent.futures import ProcessPoolExecutor
import csv
import multiprocessing

import mujoco as mj
import numpy as np

from tools import phase2_cp6_handover as fork
from telepix.cp3_raw import check
from telepix.phase2 import recorder, replay
from telepix.phase2.bench import SOLAR
from telepix.phase2.runner import images


def test(row):
    arm, pid, split = row["arm"], row["placement_id"], row["subset"]
    folder = fork.JOB/"eval"/arm/"300000"/split/"raw"/("act_"+pid)
    meta, trace = recorder.load(folder)
    check(meta["policy"]["arm"] == arm and meta["policy"]["steps"] == 300000, "Wrong policy")
    t = meta["events_ms"]["grasp"]
    start = ((t+49)//50)*50
    result = dict(arm=arm, subset=split, placement_id=pid, failure=meta["failure"],
                  grasp_ms=t, intervention_ms=start, old_lift=int("lift" in meta["events_ms"]),
                  old_hold=int("hold" in meta["events_ms"]), old_peak_mm=meta["peak_lift_mm"])
    if start >= meta["elapsed_ms"]:
        return dict(result, reason="already_stopped", new_lift=0, new_hold=0, peak_mm=meta["peak_lift_mm"],
                    duration_ms=0, new_queries=0)
    sim = recorder.create(meta)
    replay._prefix(sim, trace, start//50)
    check(sim.ms == start and "grasp" in sim.judge.events_ms and not sim.done, "Wrong trigger")
    runner = fork.runners[arm]
    runner.reset()
    # Carry the remaining arm targets from the original query to its next boundary.
    next_query = start + (300-start)%200
    with mj.Renderer(sim.model, 240, 320) as renderer:
        while not sim.done and sim.ms < start+3000 and "hold" not in sim.judge.events_ms:
            if sim.ms < next_query:
                x = trace["request"][sim.ms//50].copy()
            else:
                check(runner.needs_images == ((sim.ms-300)%200 == 0), "Query drift")
                x = runner.step(sim.observe(), images(renderer, sim.data) if runner.needs_images else None).copy()
            x[6] = SOLAR.grip
            check(sim.advance(x) is not None, "Bad action")
    r = sim.judge.summary()
    return dict(result, reason=r["failure"] or ("hold" if "hold" in r["events_ms"] else "horizon"),
                new_lift=int("lift" in r["events_ms"]), new_hold=int("hold" in r["events_ms"]),
                peak_mm=r["peak_lift_mm"], duration_ms=sim.ms-start, new_queries=runner.queries)


if __name__ == "__main__":
    with (fork.OUT/"outcomes.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["step"] == "300000" and r["grasp_ms"]]
    check(len(rows) == 32 and {r["subset"] for r in rows} == {"train50","val20"}, "Unexpected cohort")
    with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context("spawn"),
                             initializer=fork.init, initargs=("cuda",)) as pool:
        results = list(pool.map(test, rows))
    with (fork.OUT/"hold.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(len(results), "verified prefixes with a recorded grasp")

