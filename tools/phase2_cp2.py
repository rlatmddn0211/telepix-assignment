"""Phase 2 CP2 feasibility batch. The 10 development positions exclude diagnostic controls."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import mujoco as mj
import numpy as np

from telepix.build import MODEL
from telepix.phase2.bench import CASES, OFFSETS, PIN, SOLAR
from telepix.phase2.scene import MANIFEST, hash_file
from telepix.phase2.trial import run, save_frames


def write_json(path, obj):
    path.write_text(
        json.dumps(obj, allow_nan=False, ensure_ascii=False, indent=2, default=lambda x: x.item())
        + "\n",
        encoding="utf-8",
    )


def evaluate(item):
    directory, name, case, offset, aim_error, height = item
    dest = directory / case.part
    dest.mkdir(exist_ok=True, parents=True)
    report, frames = run(case, offset, aim_error=aim_error, rail_height=height)
    report["name"] = name
    write_json(dest / f"{name}.json", report)
    save_frames(frames, dest / f"{name}.npz")
    return {k: v for k, v in report.items() if k != "stages"}


def batch(directory, workers):
    jobs = []
    for c in CASES.values():
        for i, xy in enumerate(OFFSETS, 1):
            jobs.append((directory, f"case_{i:02d}", c, xy, (0, 0), -3 if c.solar else None))
    # Controller errors vs *initial position* offsets. These never enter the 10-case score.
    for c in CASES.values():
        for label, xy in [
            ("miss_x", (1.5, 0)),
            ("bias_x", (0.5, 0)),
            ("bias_y", (0, 0.5)),
            ("fine_x", (0.1, 0)),
            ("fine_y", (0, 0.1)),
        ]:
            jobs.append((directory, label, c, (0, 0), xy, -3 if c.solar else None))
    for name, c, h in [
        ("high_rail", SOLAR, 2),
        ("open_hand", replace(SOLAR, grip=0.0), -3),
        ("higher_grip", replace(SOLAR, grip=0.041), -3),
        ("mass_40g", replace(SOLAR, mass_g=40), -3),
        ("mass_15g", replace(SOLAR, mass_g=15), -3),
        ("higher_grip", replace(PIN, grip=0.914), None),
    ]:
        jobs.append((directory, name, c, (0, 0), (0, 0), h))
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(evaluate, jobs))
    runs = {}
    for part in CASES:
        trials = [r for r in rows if r["parameters"]["part"] == part and r["name"].startswith("case_")]
        if [tuple(r["offset_mm"]) for r in trials] != OFFSETS or len(set(OFFSETS)) != 10:
            raise ValueError("incomplete batch")
        runs[part] = {
            "attempts": len(trials),
            "grasp": sum(r["bilateral_grasp_ms"] >= 100 for r in trials),
            "held": sum(r["hold_ms"] == 1000 for r in trials),
            "stable": sum(r["staged"] for r in trials),
            "success": sum(r["success"] for r in trials),
            "trials": trials,
        }
        controls = [
            r for r in rows if r["parameters"]["part"] == part and not r["name"].startswith("case_")
        ]
        runs[part]["controls"] = controls
        for r in trials + controls:
            print(
                part,
                r["name"],
                r["failure"] or "pass",
                r["last_stage"],
                round(r["final_error_mm"], 4),
                round(r["max_tilt_deg"], 4),
            )
    return runs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("outputs/phase2/cp2"))
    p.add_argument("--publish", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    paths = [MODEL, MODEL.with_name("cp2.xml"), MANIFEST, MANIFEST.with_name("inhibit_clamp.json")]
    before = {path: hash_file(path) for path in paths if path.exists()}
    runs = batch(args.out, args.workers)
    for path, digest in before.items():
        if hash_file(path) != digest:
            raise ValueError(f"baseline changed: {path}")
    report = {
        "mujoco": mj.__version__,
        "numpy": np.__version__,
        "sha256": {k.name: v for k, v in before.items()},
        "scope": "Known initial XY, fixed orientation, one attempt each. No policy or training.",
        "runs": runs,
    }
    write_json(args.out / "comparison.json", report)
    if args.publish:
        args.publish.mkdir(exist_ok=True, parents=True)
        write_json(args.publish / "comparison.json", report)


if __name__ == "__main__":
    main()
