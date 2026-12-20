"""Validate Experiment 5 every 5k updates on val20, without selecting a checkpoint."""
import argparse
from collections import Counter
import fcntl
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np

from ..cp3_raw import check, digest, write_json
from .cp5_sources import CHECKPOINT, TRAIN, verify_chunks
from .cp6_eval import Task, cohort, summarize
from .exp5_data import FORMAT, JOB, START, STEPS
from .overnight import now
from .overnight_eval import score
from .placements import ROOT, freeze, read
from .rollout import record_policy

REPORTS = Path("results/phase2/exp5")
TASKS = tuple(Task("recovery", step, "val20")
              for step in range(START + 5000, START + STEPS + 1, 5000))


def inputs(root, job, task, device):
    check(task in TASKS, "Only scheduled Experiment 5 val20 milestones are allowed")
    path = task.checkpoint(job)
    cfg = read(path.parent / "config.json")
    marker = read(path.with_suffix(".json"))
    check(cfg["format"] == FORMAT and cfg["parent_sha256"] == CHECKPOINT
          and cfg["start"] == START and cfg["steps"] == STEPS
          and cfg["verified_sha256"] == digest(job / "verified.json")
          and cfg["arm"] == marker["arm"] == task.arm and cfg["execute"] == 4
          and marker["global_step"] == task.step == START + marker["added"]
          and marker["target"] == START + STEPS and marker["sha256"] == digest(path),
          "Invalid Experiment 5 checkpoint marker or lineage")
    rows, settings = cohort(root, task.subset)
    config = dict(settings, arm=task.arm, checkpoint=marker["sha256"], steps=task.step,
                  device=device, ensemble="none", experiment=5,
                  training_config_sha256=digest(path.parent / "config.json"))
    return rows, config


def audit_requests(folder, row, config):
    """Verify that current observations produced unmodified chunks on the normal clock."""
    meta = read(folder / "trial.json")
    check(meta["policy"] == config and meta["split"] == row["split"] == "val"
          and meta["xy_um"] == row["xy_um"] and meta["placement_id"] == row["placement_id"]
          and meta["kind"] == "policy" and meta["parent_id"] is None,
          "Unexpected trajectory, placement or policy")
    with np.load(folder / "trace.npz", allow_pickle=False) as trace:
        check(np.array_equal(trace["query_ms"], np.arange(300, meta["elapsed_ms"], 200))
              and np.array_equal(trace["query_ms"], trace["rgb_ms"]), "Wrong query clock")
        verify_chunks(trace)
        # A face collision can end the trial before the judge emits a touch event.
        return bool(np.any(trace["telemetry"][:, 16]))


def evaluate(root, job, task, device):
    rows, config = inputs(root, job, task, device)
    model, out = task.checkpoint(job), task.out(job)
    freeze(out / "config.json", config)
    if not (out / "summary.json").exists():
        import torch
        from ..cp4_policy import ACTRunner
        from .exp5_train import load_policy

        torch.set_num_threads(1)
        policy, info = load_policy(model, device)
        check(policy.cp4_run == dict(read(model.parent / "config.json"), updates=task.step)
              and info["stats"] == config["stats"]
              and info["split_sha256"] == TRAIN == digest(root / "splits/train.json"),
              "Inconsistent model configuration, normalization or training split")
        runner = ACTRunner(policy, info, execute=config["execute"])
        limits = read(root / "reports/limits.json")
        trials = [record_policy(out, row, runner, config, limits, recover=False) for row in rows]
        freeze(out / "summary.json", dict(attempts=len(trials), successes=sum(t["success"] for t in trials),
                                          reasons=dict(Counter(t["failure"] or "success" for t in trials)),
                                          trials=trials))

    report = score(task.step, model, task.subset, out)
    result = summarize(out, config, dict(report, added=task.step - START, arm=task.arm))
    contacts = [row["placement_id"] for row in rows
                if audit_requests(out / "raw" / ("act_" + row["placement_id"]), row, config)]
    result["diagnostics"]["physical_contact"] = len(contacts)
    result["physical_contact_ids"] = contacts
    freeze(out / "metrics.json", result)


def publish(job, reports, completed, failures):
    results = [completed[t] for t in TASKS if t in completed]
    summary = dict(experiment=5, updated_at=now(), subset="val20", execute=4, ensemble="none",
                   parent_sha256=CHECKPOINT, planned=len(TASKS), completed=len(results),
                   pending=[t.step for t in TASKS if t not in completed and t not in failures],
                   failed=[t.step for t in TASKS if t in failures], results=results)
    write_json(job / "evaluation.json", summary)
    write_json(reports / "evaluation.json", summary)


def watch(root, job, reports, device, once, lock):
    """Consume only atomically published markers. Isolate each worker's CUDA lifetime."""
    completed, failures = {}, set()
    if not (job / "evaluation.json").exists():
        publish(job, reports, completed, failures)
    while True:
        for task in TASKS:
            if task in completed or task in failures:
                continue
            model, out = task.checkpoint(job), task.out(job)
            if not model.with_suffix(".json").exists():
                if (model.parent / "finished.json").exists():
                    print(now(), "missing published milestone", task.step, flush=True)
                    failures.add(task)
                    publish(job, reports, completed, failures)
                continue
            for attempt in range(2):
                try:
                    metrics = out / "metrics.json"
                    if not metrics.exists():
                        print(now(), "start", task, flush=True)
                        subprocess.run([sys.executable, "-u", "-m", "telepix.phase2.exp5_eval",
                                        "--root", str(root), "--job", str(job), "--device", device,
                                        "--evaluate", str(task.step)],
                                       check=True, timeout=3600, pass_fds=(lock.fileno(),))
                    _, config = inputs(root, job, task, device)
                    report = read(metrics)
                    check(read(out / "config.json") == config
                          and all(report[k] == v for k, v in task._asdict().items())
                          and report["sha256"] == config["checkpoint"]
                          and report["attempts"] == len(report["outcomes"]) == 20
                          and list(report["outcomes"]) == config["placements"],
                          "Stale Experiment 5 evaluation")
                    completed[task] = report
                    print(now(), task, report["successes"], "/", report["attempts"], flush=True)
                    break
                except Exception:
                    traceback.print_exc()
                    if attempt == 0:
                        time.sleep(15)
                    else:
                        failures.add(task)
            publish(job, reports, completed, failures)
        if once or len(completed) + len(failures) == len(TASKS):
            publish(job, reports, completed, failures)
            check(not failures, "Some Experiment 5 evaluations failed. Restart to retry.")
            return
        time.sleep(10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--job", type=Path, default=JOB)
    parser.add_argument("--reports", type=Path, default=REPORTS)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--once", action="store_true", help="Evaluate published checkpoints and exit")
    parser.add_argument("--evaluate", type=int, choices=[t.step for t in TASKS], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.evaluate:
        evaluate(args.root, args.job, Task("recovery", args.evaluate, "val20"), args.device)
    else:
        args.job.mkdir(exist_ok=True, parents=True)
        with (args.job / "eval.lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            watch(args.root, args.job, args.reports, args.device, args.once, handle)
