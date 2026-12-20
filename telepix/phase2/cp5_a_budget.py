"""Post-hoc, deadline-aware A2 expert. No change to CP5 v1 or initial A2 data.

Only the two long free-space durations can change, after the grasp, lift
and one-second hold. Paths remain retimed by IK and the normal limiter.
This control was developed from the late reserve timeout, not held-out data.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ..control import PlanError
from ..cp3_raw import check, digest, write_json
from . import cp5_reserve as reserve
from .cp5_a_collect import ROOT, inverse, plan, protocol
from .cp5_branches import records
from .cp5_plan import Expert, unchanged
from .placements import read
from .replay import restore
from .runner import LIMIT_MS

# Transport, align, seat, release, retreat and remaining verification in the
# nominal expert path. The judge's clock starts while retreating.
NOMINAL_MS = 2250 + 1050 + 1250 + 750 + 1050 + 500
SHORT = {"transfer": 1.70, "retreat": .85}


class BudgetedExpert(plan.StagedExpert):
    def transport(self):
        check("hold" in self.sim.judge.events_ms, "Incomplete lift")
        self.metrics.update(transfer_start_ms=self.sim.ms,
                            short_path=LIMIT_MS-self.sim.ms < NOMINAL_MS)
        super().transport()

    def move(self, phase, xyz, seconds, *args, **kwargs):
        if self.metrics.get("short_path"):
            seconds = SHORT.get(phase, seconds)
        super().move(phase, xyz, seconds, *args, **kwargs)


def test_case(row):
    pid, ms = row["placement_id"], row["branch_ms"]
    check(pid.startswith("reserve_") and
          digest(reserve.PARENTS/"raw"/("act_"+pid)/"audit.json") == row["parent_sha256"],
          "Changed reserve parent")
    def restored():
        return restore(reserve.PARENTS, "act_"+pid, ms)
    sim = restored()
    teacher = BudgetedExpert(sim)
    base = dict(placement_id=pid, branch_ms=ms, initial_success=row["success"],
                initial_ms=row["elapsed_ms"], initial_failure=row["failure"])
    try:
        result = teacher.run()
        if not teacher.metrics["short_path"]:
            check(all(result[k] == row[k] for k in result), "Default path diverged")
        commands = np.asarray([a for _,a in teacher.commands])
        inv = inverse(commands, read(ROOT/"protocol.json")["stats"]["action"])
        second = restored()
        for cmd in inv:
            unchanged(teacher.before, second, cmd, second.advance(cmd))
        replay = second.finish()
        check(result["elapsed_ms"] == replay["elapsed_ms"] and replay["success"] and
              replay["strict_ms"] >= 1000 and replay["max_verify_error_mm"] <= .05,
              "Deadline replay")
        base.update(success=result["success"], elapsed_ms=sim.ms, strict_ms=result["strict_ms"],
                    max_hole_mm=result["max_verify_error_mm"], inverse_hole_mm=replay["max_verify_error_mm"],
                    inverse_success=replay["success"])
    except PlanError as exc:
        base.update(success=False, failure=exc.code)
    base.update(transfer_start_ms=teacher.metrics.get("transfer_start_ms"),
                short_path=teacher.metrics.get("short_path", False))
    if base["short_path"]:
        old = Expert(restored(), "A")
        nominal = plan.StagedExpert(restored())
        base["v1_elapsed_ms"] = old.run()["elapsed_ms"]
        try:
            nominal.run()
        except PlanError as exc:
            check(exc.code == row["failure"], "First failure changed")
        base.update(nominal_stage=nominal.stage, nominal_strict_ms=nominal.sim.finish()["strict_ms"])
        count = (base["transfer_start_ms"]-ms)//50
        check(all(a == b and np.array_equal(x,y) for (a,x),(b,y) in zip(
              teacher.commands[:count], nominal.commands[:count], strict=True)), "Modified pretransport")
    return base


def main():
    check(read(ROOT/"protocol.json") == protocol(), "Changed version")
    source = ROOT/"confirmation/inputs.json"
    trials = read(source)["rows"]
    check(len(trials) == 19 and len({r["placement_id"] for r in trials}) == 19, "Wrong confirmation")
    # Verify that this switch is inactive for the whole recorded bank.
    starts = []
    for row in records(ROOT/"physical.jsonl"):
        with np.load(ROOT/"branches"/row["id"]/"trace.npz") as t:
            starts.append(int(t["ms"][np.flatnonzero(t["phase"]=="transfer")[0]]))
    check(max(starts) + NOMINAL_MS <= LIMIT_MS, "Bank needs a new version")
    with ProcessPoolExecutor(6) as pool:
        cases = list(pool.map(test_case, trials))
    out = dict(code_sha256=digest(__file__), confirmation_sha256=digest(source),
               physical_sha256=digest(ROOT/"physical.jsonl"), unchanged=len(starts),
               latest_transfer_ms=max(starts), short_seconds=SHORT, nominal_ms=NOMINAL_MS,
               reserve_count=len(trials), initial_ok=sum(r["initial_success"] for r in cases),
               revised_ok=sum(r["success"] and r["inverse_success"] for r in cases),
               short_count=sum(r["short_path"] for r in cases), training_eligible=False,
               post_hoc=True, optimizer_steps=0, rows=cases)
    write_json(ROOT/"confirmation/budget.json", out)
    print(out["initial_ok"], out["revised_ok"], out["short_count"])


if __name__ == "__main__":
    main()
