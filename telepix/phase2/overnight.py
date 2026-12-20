"""Run the 200,000-update solar PCB ACT curriculum. Restart with the same command."""
import argparse
from datetime import datetime, timezone
import fcntl
from math import ceil
from pathlib import Path
import time

from ..cp3_raw import check, digest, write_json
from .placements import ROOT, freeze, read

RUN = Path("outputs/phase2/cp4/act200k")
STAGES = (("pilot1", 40), ("train10", 38), ("train50", 234))
TARGET = 200_000


def make_plan(root, batch):
    stages = []
    offset = 0
    for name, epochs in STAGES:
        info = read(root / name / "cp3.json")
        steps = ceil(info["rows"] / batch)
        stop = offset + epochs * steps
        stages.append(dict(subset=name, epochs=epochs, rows=info["rows"],
                           steps_per_epoch=steps, offset=offset, stop=stop))
        offset = stop
    check(offset == TARGET, "Unexpected dataset size or batch size for 200k")
    return dict(target=TARGET, batch=batch, stages=stages)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run_all(root, job):
    from .train import BATCH, checkpoint, config, train
    plan = make_plan(root, BATCH)
    freeze(job / "plan.json", plan)
    parent = None
    for stage in plan["stages"]:
        subset, epochs = stage["subset"], stage["epochs"]
        run = job / subset
        latest = run / "latest.pt"
        final = run / f"epoch_{epochs:03d}.pt"
        parent_hash = digest(parent) if parent else None
        reports = {tag: digest(root / "reports" / f"{subset}_{tag}.json")
                   for tag in ("readback", "smoke", "physics")}
        expected = config(subset, reports, "cuda", parent_hash)

        def validate(path):
            saved = checkpoint(path)
            check(saved["config"] == expected == read(run / "config.json"),
                  f"Unexpected lineage, dataset or code for {path}")
            check(saved["updates"] == saved["epoch"] * stage["steps_per_epoch"]
                  and 0 < saved["epoch"] <= epochs, f"Invalid progress for {path}")
            return saved["epoch"]

        completed = validate(latest) if latest.exists() else 0
        if completed < epochs:
            # A crash during the very first epoch leaves a config but no optimizer state.
            # Preserve that attempt and start the stage from its immutable parent again.
            if not completed and (run / "config.json").exists():
                check(read(run / "config.json") == expected and not any(run.glob("epoch_*")),
                      f"Cannot safely restart incomplete run {run}")
                run.rename(job / f"{subset}.partial-{time.time_ns()}")
            print(now(), subset, "start", completed, "target epochs", epochs,
                  "global offset", stage["offset"], flush=True)
            train(root, subset, run, epochs, device="cuda",
                  parent=None if completed else parent, resume=bool(completed))
        check(validate(final) == epochs, "Missing final checkpoint")
        parent = final
        print(now(), subset, "complete", stage["stop"], "/", TARGET, flush=True)
    write_json(job / "finished.json", dict(updated_at=now(), steps=TARGET,
                                          checkpoint=str(parent), sha256=digest(parent)))


def status(job):
    plan = read(job / "plan.json")
    for stage in plan["stages"]:
        run = job / stage["subset"]
        files = sorted(run.glob("epoch_*.json"))
        if not files:
            print(stage["subset"], "waiting for first full epoch")
            break
        info = read(files[-1])
        step = stage["offset"] + info["updates"]
        print(stage["subset"], f'epoch {info["epoch"]}/{stage["epochs"]}',
              f'{step:,}/{TARGET:,}', f'loss {info["mean_loss"]:.6f}',
              f'last epoch {time.time()-files[-1].stat().st_mtime:.0f}s ago')
        if step < stage["stop"]:
            if len(files) > 1:
                first = files[max(0, len(files)-11)]
                sec = files[-1].stat().st_mtime - first.stat().st_mtime
                rate = sec / (info["updates"] - read(first)["updates"])
                print(f'{rate:.3f}s/update over recent epochs, extrapolated {(TARGET-step)*rate/3600:.2f}h left')
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--job", type=Path, default=RUN)
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    if args.status:
        status(args.job)
    else:
        args.job.mkdir(parents=True, exist_ok=True)
        with (args.job / "train.lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run_all(args.root, args.job)
