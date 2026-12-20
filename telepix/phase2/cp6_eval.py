"""Watch both CP6 arms and run one autonomous, reset-to-finish evaluation at a time."""
import argparse
from collections import Counter
import fcntl
from pathlib import Path
import subprocess
import sys
import time
import traceback
from typing import NamedTuple

import numpy as np

from ..cp3_raw import check, digest, write_json
from .cp5_sources import CHECKPOINT, a_signals, progress
from .overnight import RUN, now
from .overnight_eval import score
from .placements import ROOT, freeze, load, read
from .rollout import record_policy

JOB = Path("outputs/phase2/cp6/dual100k")
STEPS = (205000, 210000, 225000, 250000, 275000, 300000)
ARMS = ("base", "recovery")
COUNTS = {"val20": 20, "train50": 50}


class Task(NamedTuple):
    arm: str
    step: int
    subset: str

    def checkpoint(self, job):
        return job / self.arm / f"step_{self.step}.pt"

    def out(self, job):
        return job / "eval" / self.arm / str(self.step) / self.subset


TASKS = tuple(Task(arm, step, subset) for step in STEPS for subset in COUNTS
              if subset == "val20" or step == STEPS[-1] for arm in ARMS)


def inputs(root, job, task, device):
    check(task in TASKS, "Unscheduled CP6 evaluation")
    model = task.checkpoint(job)
    marker = read(model.with_suffix(".json"))
    check(marker["arm"] == task.arm and marker["global_step"] == task.step
          and marker["sha256"] == digest(model), "Checkpoint marker mismatch")
    rows, settings = cohort(root, task.subset)
    config = dict(settings, arm=task.arm, checkpoint=marker["sha256"], steps=task.step, device=device)
    return rows, config, read(root / "reports/limits.json")


def cohort(root, subset):
    check(subset in COUNTS, "Unknown evaluation subset")
    split = "val" if subset == "val20" else "train"
    rows = load(root, split)
    placements = [r["placement_id"] for r in rows]
    check(len(set(placements)) == len(rows) == COUNTS[subset]
          and all(r["split"] == split for r in rows), "Wrong placement bank")
    # CP4 inherited pilot1 normalization through train10 and train50.
    return rows, dict(subset=subset, placements=placements, limits=digest(root / "reports/limits.json"),
                      execute=4, stats=read(root / "pilot1/cp3.json")["stats"], recover=False)


def signals(folder):
    """Measure CP5 approach errors and board progress independently of hand travel."""
    record = read(folder / "trial.json")
    events = record["events_ms"]
    reached = list(events)
    with np.load(folder / "trace.npz", allow_pickle=False) as trace:
        z = trace["telemetry"]
        if "query_ms" in trace:
            reached += [name for name, times in a_signals(z, trace["query_ms"]).items() if times]
        if "hold" in events:
            carried = progress(z)[events["hold"]-1:events.get("seat", len(z))]
            if np.any(carried >= .05):
                reached.append("board_progress_5pct")
    if record["success"]:
        reached.append("success")
    return reached


def evaluate(root, job, task, device):
    """Isolated worker. Existing raw episodes are audited and replayed by record_policy."""
    rows, config, limits = inputs(root, job, task, device)
    model, out = task.checkpoint(job), task.out(job)
    freeze(out / "config.json", config)
    if not (out / "summary.json").exists():
        import torch
        from ..cp4_policy import ACTRunner
        from .cp6_train import load_policy

        torch.set_num_threads(1)
        policy, info = load_policy(model, device)
        check(policy.cp4_run["updates"] == task.step and info["stats"] == config["stats"]
              and info["split_sha256"] == digest(root / "splits/train.json"),
              "Wrong checkpoint step, CP4 normalization or training bank")
        runner = ACTRunner(policy, info, execute=config["execute"])
        trials = [record_policy(out, row, runner, config, limits, recover=False) for row in rows]
        freeze(out / "summary.json", dict(attempts=len(trials), successes=sum(t["success"] for t in trials),
                                          reasons=dict(Counter(t["failure"] or "success" for t in trials)),
                                          trials=trials))
    report = score(task.step, model, task.subset, out)
    freeze(out / "metrics.json", summarize(out, config, dict(report, arm=task.arm)))


def summarize(out, config, result):
    trials = read(out / "summary.json")["trials"]
    check([t["placement_id"] for t in trials] == config["placements"]
          and all(t["id"] == "act_" + t["placement_id"] and not t["branches"] for t in trials),
          "Unexpected evaluation placements or interventions")
    outcomes = {t["placement_id"]: signals(out / "raw" / t["id"]) for t in trials}
    check(result["successes"] == sum("success" in s for s in outcomes.values()), "Wrong success count")
    extra = {k: sum(k in s for s in outcomes.values()) for k in ("early", "clearance", "board_progress_5pct")}
    return dict(result, diagnostics=extra, outcomes=outcomes)


def baseline(root, reference):
    """Read existing CP4 results only. No reference data is used by the optimizer."""
    results = {}
    for subset in COUNTS:
        out = reference / subset
        if not (out / "metrics.json").exists():
            print(now(), "missing CP4 reference", subset, flush=True)
            continue
        config, report = read(out / "config.json"), read(out / "metrics.json")
        _, expected = cohort(root, subset)
        check(report["step"] == 200000 and report["subset"] == subset
              and report["sha256"] == config["checkpoint"] == CHECKPOINT
              and all(config[k] == v for k, v in expected.items()), "Wrong CP4 reference")
        results[subset] = summarize(out, config, dict(report, arm="cp4"))
    return results


def paired(reference, candidate):
    """List gains and regressions at the same XY, retaining strict success as its own outcome."""
    check(reference.keys() == candidate.keys(), "Cannot compare different placement banks")
    stages = ("grasp", "lift", "hold", "board_progress_5pct", "seat", "release", "success")
    result = {}
    for stage in stages:
        a, b = ({pid for pid, outcomes in arm.items() if stage in outcomes} for arm in (reference, candidate))
        result[stage] = dict(both=len(a & b), neither=len(reference) - len(a | b),
                             regressions=sorted(a - b), gains=sorted(b - a))
    return result


def publish(job, completed, failures, reference):
    comparisons = []
    reports = []
    for task in TASKS:
        if task not in completed:
            continue
        report = completed[task]
        reports.append({k: v for k, v in report.items() if k != "outcomes"})
        if task.subset in reference:
            prior = reference[task.subset]["outcomes"]
            comparisons.append(dict(step=task.step, subset=task.subset, reference="cp4", arm=task.arm,
                                    events=paired(prior, report["outcomes"])))
        other = Task("base", task.step, task.subset)
        if task.arm == "recovery" and other in completed:
            comparisons.append(dict(step=task.step, subset=task.subset, reference="base", arm=task.arm,
                                    events=paired(completed[other]["outcomes"], report["outcomes"])))
    cp4 = [{k: v for k, v in report.items() if k != "outcomes"} for report in reference.values()]
    write_json(job / "evaluation.json", dict(updated_at=now(), planned=len(TASKS), completed=len(reports), cp4=cp4,
               pending=[t._asdict() for t in TASKS if t not in completed and t not in failures],
               failed=[t._asdict() for t in failures], results=reports, paired=comparisons))


def watch(root, job, device, once, lock):
    reference = baseline(root, RUN / "eval/200000")
    completed, failures = {}, set()
    if not (job / "evaluation.json").exists():
        publish(job, completed, failures, reference)
    while True:
        for task in TASKS:
            if task in completed or task in failures:
                continue
            model = task.checkpoint(job)
            marker = model.with_suffix(".json")
            if not marker.exists() and not (model.parent / "finished.json").exists():
                continue
            metrics = task.out(job) / "metrics.json"
            for attempt in range(2):
                try:
                    if metrics.exists():
                        _, config, _ = inputs(root, job, task, device)
                        check(read(task.out(job) / "config.json") == config, "Changed evaluation settings")
                    else:
                        print(now(), "start", task, flush=True)
                        # Release the CUDA context between runs. Keep the lock even on watcher exit.
                        subprocess.run([sys.executable, "-u", "-m", "telepix.phase2.cp6_eval",
                                        "--root", str(root), "--job", str(job), "--device", device,
                                        "--evaluate", task.arm, str(task.step), task.subset],
                                       check=True, timeout=3600, pass_fds=(lock.fileno(),))
                    report = read(metrics)
                    config = read(task.out(job) / "config.json")
                    check(all(report[k] == v for k, v in task._asdict().items())
                          and report["sha256"] == read(marker)["sha256"]
                          and report["attempts"] == len(report["outcomes"]) == COUNTS[task.subset]
                          and list(report["outcomes"]) == config["placements"],
                          "Stale CP6 evaluation")
                    completed[task] = report
                    print(now(), task, report["successes"], "/", report["attempts"], flush=True)
                    break
                except Exception:
                    traceback.print_exc()
                    if attempt == 0:
                        time.sleep(15)
                    else:
                        failures.add(task)
            publish(job, completed, failures, reference)
        if once or len(completed) + len(failures) == len(TASKS):
            publish(job, completed, failures, reference)
            check(not failures, "CP6 evaluation failed. Restart the watcher to retry failed jobs.")
            return
        time.sleep(10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--job", type=Path, default=JOB)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--once", action="store_true", help="Evaluate available checkpoints and exit")
    parser.add_argument("--evaluate", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.evaluate:
        arm, step, subset = args.evaluate
        evaluate(args.root, args.job, Task(arm, int(step), subset), args.device)
    else:
        args.job.mkdir(exist_ok=True, parents=True)
        with (args.job / "eval.lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            watch(args.root, args.job, args.device, args.once, handle)
