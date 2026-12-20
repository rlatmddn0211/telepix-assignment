"""CP3 deterministic first attempts, atomic raw data and nested train selection."""

import argparse
import atexit
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import fcntl
import json
import multiprocessing as mp
from pathlib import Path
import shutil
import sys
from time import perf_counter

import mujoco as mj
import numpy as np

from .cp3_raw import capture, check, digest, verify_files, write_json
from .expert import run_episode
from .splits import SEED, TRAIN10_CELLS, load_split
from .task import make_model
from .validate_cp2 import save_trial

_model = _renderer = None


def _init_worker():
    global _model, _renderer
    _model = make_model()
    _renderer = mj.Renderer(_model, 240, 320)
    atexit.register(_renderer.close)


def _read(p):
    return json.loads(p.read_text())


def _append(root, stem, event, **details):
    record = {"attempt_id": stem + "_01", "placement_id": stem, "event": event,
              "utc": datetime.now(timezone.utc).isoformat(), **details}
    with (root / "attempts.jsonl").open("a") as log:
        fcntl.flock(log, fcntl.LOCK_EX)
        log.write(json.dumps(record, allow_nan=False)+"\n")
        log.flush()


def _capture_one(job):
    root, row = job
    stem = row["placement_id"]
    raw = root / "raw"
    pending = raw / ("."+stem)
    final = raw / stem
    if final.exists():
        audit = verify_files(final)
        check(_read(final / "trial.json")["xy_m"] == row["xy_m"], "Mismatched coordinates")
        return stem, audit["success"]
    start = perf_counter()
    if pending.exists():
        # A stopped conversion is resumable only if the original physics is intact.
        receipt = _read(pending / "physics.json")
        for key in ("trial.json", "trace.npz"):
            check(digest(pending / key) == receipt[key], "Original data lost")
        _append(root, stem, "resume_conversion")
    else:
        pending.mkdir()
        _append(root, stem, "reserved")
        episode = run_episode(_model, row["xy_m"])
        trial = episode.report
        trial.update(placement_id=stem, attempt_id=stem+"_01", seed=SEED,
                     cell=row["cell"], rank=row["rank"], xy_um=[row["x_um"], row["y_um"]])
        save_trial(pending, "trial", episode)
        (pending / "trial.npz").rename(pending / "trace.npz")
        receipt = {name: digest(pending / name) for name in ("trial.json", "trace.npz")}
        receipt["expert_s"] = perf_counter()-start
        write_json(pending / "physics.json", receipt)
        _append(root, stem, "physics", success=trial["success"], failure=trial["failure"])
    try:
        audit = capture(_model, pending, _renderer)
        verify_files(pending)
    except Exception as exc:
        _append(root, stem, "audit_error", error=str(exc))
        raise
    pending.rename(final)
    _append(root, stem, "complete", success=audit["success"], seconds=perf_counter()-start,
            audit=digest(final / "audit.json"))
    return stem, audit["success"]


def _freeze(root):
    base = Path(__file__).resolve().parent.parent
    source = ["build", "robot", "task", "control", "ik", "expert", "metrics", "events", "splits",
              "replay_cp2", "cp3_raw", "validate_cp2", "collect_cp3"]
    paths = [base / "telepix" / (s+".py") for s in source]
    paths += sorted(f for f in (base/"assets").rglob("*") if f.is_file())
    config = {"mujoco": mj.__version__, "numpy": np.__version__, "python": sys.version,
              "seed": SEED, "physics_s": .001, "fps": 20, "init_steps": 6,
              "cameras": ["external", "wrist"], "image_hw": [240, 320],
              "manifest": digest(root / "splits/manifest.json"),
              "files": {str(p.relative_to(base)): digest(p) for p in paths}}
    target = root / "config.json"
    if target.exists():
        check(_read(target) == config, "Simulation version changed. Use a new root.")
    else:
        write_json(target, config)


def pilot(root):
    folder = root / "raw/case_01"
    folder.mkdir(parents=True, exist_ok=True)
    for ext, name in (("json","trial"),("npz","trace")):
        shutil.copyfile(f"results/cp2/case_01.{ext}", folder/f"{name}.{ext}")
    if (folder / "audit.json").exists():
        verify_files(folder)
    else:
        model = make_model()
        with mj.Renderer(model, 240, 320) as renderer:
            capture(model, folder, renderer)
    write_json(root / "index/pilot.json", ["case_01"])


def _require(root, name, n):
    for kind in ("readback", "act", "physics"):
        row = _read(root / "reports" / f"{name}_{kind}.json")
        check(row["passed"] and row["episodes"] == n, f"{kind} check missing for {name}")


def collect(root, name, jobs):
    start = perf_counter()
    _require(root.parent / "pilot", "pilot", 1)
    _freeze(root)
    (root / "raw").mkdir(exist_ok=True)
    if name != "dev":
        check(_read(root / "reports/dev.json")["passed"], "Development gate failed")
    if name == "train100":
        _require(root, "train10", 10)
    rows = load_split(root, "dev" if name == "dev" else "train")
    with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("spawn"),
                             initializer=_init_worker) as pool:
        def batch(tasks):
            results = []
            for stem, success in pool.map(_capture_one, [(root, row) for row in tasks]):
                results.append((stem, success))
                print(f"{stem}: {'PASS' if success else 'FAIL'}", flush=True)
            return results

        if name == "dev":
            trials = batch(rows)
            n = sum(success for _, success in trials)
            passed = len(trials) == 50 and n >= 45
            write_json(root / "reports/dev.json", dict(attempts=len(trials), successes=n,
                       passed=passed, trials=trials, seconds=perf_counter()-start))
            check(passed, "Below development threshold")
        else:
            cells = TRAIN10_CELLS if name == "train10" else tuple(range(25))
            quota = 1 if name == "train10" else 4
            accepted = {cell: [] for cell in cells}
            for rank in range(20):
                tasks = [r for r in rows if r["rank"] == rank and r["cell"] in accepted
                         and len(accepted[r["cell"]]) < quota]
                if not tasks:
                    break
                for (stem, ok), row in zip(batch(tasks), tasks, strict=True):
                    if ok:
                        accepted[row["cell"]].append(stem)
            check(all(len(x) == quota for x in accepted.values()), "Quota not met")
            ids = [stem for group in accepted.values() for stem in group]
            if name == "train100":
                small = _read(root / "index/train10.json")
                check(set(small) <= set(ids), "Subset changed")
                ids = small + [i for i in ids if i not in small]
            write_json(root / "index" / f"{name}.json", ids)
    print(f"{name} complete in {perf_counter()-start:.1f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("name", choices=("pilot", "dev", "train10", "train100"))
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.name == "pilot":
        pilot(args.root)
    else:
        collect(args.root, args.name, args.jobs)
