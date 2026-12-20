"""Pass every CP3 train100 readback command through CP4 and replay until terminal."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from telepix.build import HOME
from telepix.cp3_raw import check, digest, write_json
from telepix.cp4_control import Controller, MotionLimiter, WARMUP_STEPS
from telepix.splits import load_split
from telepix.task import make_model, reset_task


BASE = Path(__file__).resolve().parents[1]
_model = None


def _trial(args):
    global _model
    if _model is None:
        _model = make_model()
    stem, path, expected, xy = args
    check(digest(path) == expected["sha256"], f"LeRobot readback changed: {stem}")
    actions = np.load(path, allow_pickle=False)
    check(actions.dtype == np.float32 and actions.ndim == 2 and actions.shape[1] == 7,
          f"Expected float32 [N,7] in {stem}")
    # All rows must pass the limiter, including demonstration rows after success.
    limiter = MotionLimiter(_model)
    applied = np.stack([limiter.apply(a) for a in actions])
    np.testing.assert_array_equal(applied, actions)
    c = Controller(_model, reset_task(_model, xy))
    c.warmup()
    for a in actions:
        if c.done:
            break
        goal = c.advance(a)
        np.testing.assert_array_equal(goal, a)
    result = c.finish()
    return stem, dict(success=result["success"], failure=result["failure"],
                      events_ms=result["events_ms"], stop_ms=c.ticks,
                      cp3_seated_ms=expected["seated_ms"], checked=len(actions),
                      executed=result["limiter"]["commands"],
                      limited=limiter.limited, max_correction=float(abs(applied - actions).max()))


def _open():
    """CP2's short negative recording ends without a valid grasp."""
    path = BASE / "results/cp2/open_gripper/case_01"
    expected = json.loads(path.with_suffix(".json").read_text())
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as trace:
        commands = trace["action"]
    np.testing.assert_array_equal(commands[:WARMUP_STEPS], np.tile(np.r_[HOME, 0.], (WARMUP_STEPS, 1)))
    model = make_model()
    c = Controller(model, reset_task(model, expected["xy_m"]))
    c.warmup()
    for a in commands[WARMUP_STEPS:]:
        if c.done:
            break
        np.testing.assert_array_equal(c.advance(a), a)
    outcome = c.finish()
    return dict(cp2_failure=expected["failure"], failure=outcome["failure"],
                success=outcome["success"], stop_ms=c.ticks)


def verify(root, out, jobs):
    reference = BASE / "results/cp3/train100_physics.json"
    manifest = json.loads(reference.read_text())
    ids = json.loads((root / "index/train100.json").read_text())
    allowed = {r["placement_id"]: r["xy_m"] for r in load_split(root, "train")}
    check(manifest["passed"] and len(ids) == len(set(ids)) == 100
          and ids == list(manifest["cases"]) and set(ids) <= allowed.keys(),
          "Expected the frozen set of 100 training IDs")
    tasks = [(stem, root / "index/train100_readback" / f"{stem}.npy",
              manifest["cases"][stem], allowed[stem]) for stem in ids]
    results = {}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, (stem, row) in enumerate(pool.map(_trial, tasks), 1):
            results[stem] = row
            if i % 10 == 0:
                print(f"Physics replays {i}/100", flush=True)
    negative = _open()
    successes = sum(r["success"] for r in results.values())
    unchanged = sum(r["success"] and r["stop_ms"] == r["cp3_seated_ms"] for r in results.values())
    total = {k: sum(r[k] for r in results.values()) for k in ("checked", "executed", "limited")}
    passed = (successes == unchanged == 100 and total["checked"] == 27200 and total["limited"] == 0
              and not negative["success"] and negative["failure"] == negative["cp2_failure"]
              == "grasp_failed" and negative["stop_ms"] == 4700)
    report = dict(passed=passed, source="train100_readback", source_manifest_sha256=digest(reference),
                  controller_sha256=digest(BASE / "telepix/cp4_control.py"),
                  judge_base_sha256=digest(BASE / "telepix/events.py"),
                  mujoco=mj.__version__, numpy=np.__version__, episodes=len(results),
                  successes=successes, cp3_success_time_matches=unchanged,
                  targets=total, max_abs_correction=max(r["max_correction"] for r in results.values()),
                  cp2_open_control=negative, cases=results)
    write_json(out, report)
    check(passed, "CP4 control verification failed")
    print(f"{successes}/100 successes at CP3 event times, {total}, open control passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/cp3/v1"))
    parser.add_argument("--out", type=Path, default=Path("outputs/cp4/control.json"))
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    verify(args.root, args.out, args.jobs)
