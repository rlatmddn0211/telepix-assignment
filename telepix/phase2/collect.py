"""Batch collection with initial-position separation and immutable first attempts."""

import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..cp3_raw import check, digest, write_json
from .bench import OFFSETS, SOLAR
from .placements import COUNTS, ROOT, freeze, load, prepare, read
from .recorder import collect, metadata
from .replay import fork, replay

DEV = "dev_corrections"
BRANCHES = [(name, ms, kind) for name in ("bias_y", "negative_y")
            for ms, kind in ((2300, "pregrasp"), (8900, "held"))]


def controls():
    for i, xy in enumerate(OFFSETS, 1):
        row = dict(placement_id=f"central_{i:02d}", split="dev", xy_um=[int(a*1000) for a in xy])
        yield metadata(row, name=f"case_{i:02d}", kind="control")
    row = dict(placement_id="central_01", split="dev", xy_um=[0, 0])
    for name, error in (("miss_x", (1.5, 0)), ("bias_x", (.5, 0)), ("fine_x", (.1, 0)),
                        ("bias_y", (0, .5)), ("negative_y", (0, -.5)), ("fine_y", (0, .1))):
        yield metadata(row, name=name, kind="control", error=error)
    yield metadata(row, name="high_rail", kind="control", rail=2)
    for name, changes in (("open_hand", dict(grip=0.)), ("higher_grip", dict(grip=.041)),
                          ("mass_40g", dict(mass_g=40.)), ("mass_15g", dict(mass_g=15.))):
        yield metadata(row, name=name, kind="control", case=replace(SOLAR, **changes))


def summarize(r):
    return {key: r[key] for key in ("id", "success", "failure", "elapsed_ms", "events_ms",
                                    "max_verify_error_mm", "staged", "limiter")}


def capture_one(item):
    root, m = item
    r = collect(root, m, render=m["kind"]=="expert" or m["id"] in ("bias_y", "negative_y", "case_01"))
    replay(root, m["id"])
    if r["kind"] == "expert":
        check(r["success"] and r["limiter"]["limited"] == 0, f"Review training attempt {r['id']}: {r}")
    print(r["id"], r["failure"] or "pass", r["elapsed_ms"], r["max_verify_error_mm"], flush=True)
    return summarize(r)


def branch_one(item):
    root, (name, ms, kind) = item
    eid = f"{name}_{kind}"
    r = fork(root, name, eid, ms, kind)
    check(r["success"] and r["limiter"]["limited"] == 0 and r["correction_steps"] > 0,
          f"Invalid branch {r}")
    replay(root, eid)
    print(eid, "strict", r["max_verify_error_mm"], flush=True)
    return dict(summarize(r), parent=name, branch_ms=ms, kind=kind,
                correction_steps=r["correction_steps"])


def physics_one(item):
    root, subset, eid = item
    data = root / "readback" / subset / (eid + ".npy")
    expected = read(root / "reports" / f"{subset}_readback.json")["readback_sha256"]
    check(digest(data) == expected[data.name], "Readback changed since export")
    readback = replay(root, eid, np.load(data, allow_pickle=False))
    print(subset, eid, "readback", readback["max_verify_error_mm"], flush=True)
    return dict(summarize(dict(readback, id=eid)), sha256=digest(data))


def parallel(fn, items, jobs):
    if jobs == 1 or len(items) == 1:
        return list(map(fn, items))
    with ProcessPoolExecutor(max_workers=min(jobs,len(items)), mp_context=mp.get_context("spawn")) as pool:
        return list(pool.map(fn, items))


def batch(root, mode, jobs):
    prepare(root)
    if mode == "controls":
        rows = parallel(capture_one, [(root, m) for m in controls()], jobs)
        ref = read(Path("results/phase2/cp2/comparison.json"))["runs"]["solar_pcb"]
        known = {r["name"]:r for r in ref["trials"] + ref["controls"]}
        for r in rows:
            if r["id"] in known:
                refrow = known[r["id"]]
                for key in ("success", "failure", "staged"):
                    check(r[key] == refrow[key], f"Control {r['id']} {key} mismatch")
                if r["failure"] == "collision":
                    check(r["elapsed_ms"] == round(refrow["duration_s"]*1000), "Collision timing")
        check(set(known) == {r["id"] for r in rows} - {"negative_y"}, "Incomplete controls")
    elif mode == DEV:
        rows = parallel(branch_one, [(root, job) for job in BRANCHES], jobs)
    else:
        target = COUNTS[mode]
        assigned = load(root)[:target]
        rows = []
        pending = []
        for row in assigned:
            folder = root / "raw" / row["placement_id"]
            if folder.exists():
                trial = collect(root, metadata(row))
                check(trial["success"] and trial["limiter"]["limited"] == 0, "Unapproved trial")
                rows.append(summarize(trial))
            else:
                pending.append((root, metadata(row)))
        rows.extend(parallel(capture_one, pending, jobs))
        mapping = {r["id"]: r for r in rows}
        rows = [mapping[r["placement_id"]] for r in assigned]
        check(len(rows) == target, "Incomplete training subset")
    if mode != "controls":
        freeze(root / "index" / (mode+".json"), [r["id"] for r in rows])
    write_json(root/"reports"/(mode+"_native.json"), dict(episodes=rows, passed=True))


def physics(root, subset, jobs):
    report = root / "reports" / f"{subset}_readback.json"
    ids = read(root / "index" / f"{subset}.json")
    check(read(report)["passed"], "Unverified readback")
    trials = parallel(physics_one, [(root, subset, name) for name in ids], jobs)
    write_json(root / "reports" / f"{subset}_physics.json", dict(
        passed=all(r["success"] for r in trials), readback_sha256=digest(report),
        trials=trials, max_error_mm=max(r["max_verify_error_mm"] for r in trials)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("controls", DEV, *COUNTS))
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--physics", action="store_true")
    args = p.parse_args()
    (physics if args.physics else batch)(args.root, args.mode, args.jobs)


if __name__ == "__main__":
    main()
