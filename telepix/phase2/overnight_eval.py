"""Evaluate frozen 200k milestones independently of optimization, without using test100."""

from collections import Counter
import fcntl
import json
import subprocess
import sys
import time
import traceback

from ..cp3_raw import check, digest, write_json
from .overnight import RUN, ROOT, now
from .placements import COUNTS, read

# The first train10 positions include the fixed pilot. Validation is never mined for data.
SCHEDULE = {
    "pilot1": {20: ("pilot1",), 40: ("pilot1",)},
    "train10": {5: ("pilot1",), 20: ("pilot1",), 38: ("val20", "train10")},
    "train50": {5: ("val20",), **{i: ("val20",) for i in range(25, 226, 25)},
                100: ("val20", "train10"), 200: ("val20", "train10"),
                234: ("val20", "train50")},
}


def milestones(plan):
    for stage in plan["stages"]:
        name = stage["subset"]
        for epoch, subsets in SCHEDULE[name].items():
            check(0 < epoch <= stage["epochs"] and (epoch == stage["epochs"] or epoch % 5 == 0),
                  "Expected a stored milestone")
            step = stage["offset"] + stage["steps_per_epoch"] * epoch
            model = RUN / name / f"epoch_{epoch:03d}.pt"
            for subset in subsets:
                yield step, model, subset


def score(step, model, subset, out):
    summary = read(out / "summary.json")
    config = read(out / "config.json")
    trials = summary["trials"]
    n = 20 if subset == "val20" else COUNTS[subset]
    check(len(trials) == n == len(set(t["placement_id"] for t in trials))
          and config["checkpoint"] == digest(model) and config["subset"] == subset
          and not config["recover"], "Wrong evaluation data")
    events = Counter()
    for trial in trials:
        record = read(out / "raw" / trial["id"] / "trial.json")
        check(record["split"] == ("val" if subset == "val20" else "train")
              and record["policy"] == config, "Wrong split or policy")
        events.update(record["events_ms"].keys())
    return dict(step=step, checkpoint=str(model), sha256=config["checkpoint"],
                subset=subset, attempts=n, successes=summary["successes"],
                reasons=summary["reasons"], reached=dict(events),
                mean_limited_fraction=sum(t["limited_fraction"] for t in trials)/n,
                first_missing=dict(Counter(t["first_missing_event"] or "none" for t in trials)))


def run():
    plan = read(RUN / "plan.json")
    jobs = list(milestones(plan))
    for step, model, subset in jobs:
        out = RUN / "eval" / f"{step:06d}" / subset
        while not model.exists():
            if (RUN / "finished.json").exists():
                raise FileNotFoundError(model)
            time.sleep(10)
        for attempt in range(2):
            try:
                if not (out / "summary.json").exists():
                    print(now(), "start", step, subset, flush=True)
                    subprocess.run([sys.executable, "-u", "-m", "telepix.phase2.rollout",
                                    str(model), "--root", str(ROOT), "--out", str(out),
                                    "--subset", subset, "--device", "cuda", "--execute", "4"],
                                   check=True, timeout=3600)
                report = score(step, model, subset, out)
                write_json(out / "metrics.json", report)
                print(now(), json.dumps(report), flush=True)
                break
            except Exception:
                traceback.print_exc()
                if attempt == 0:
                    time.sleep(15)
                else:
                    print(now(), "failed", step, subset, flush=True)
    missing = [str(path) for step, _, subset in jobs
               if not (path := RUN / "eval" / f"{step:06d}" / subset / "metrics.json").exists()]
    write_json(RUN / "evaluation.json", dict(finished_at=now(), missing=missing, planned=len(jobs)))
    check(not missing, "Some evaluations failed, see eval.log")


if __name__ == "__main__":
    with (RUN / "eval.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
