"""Re-execute the actions read back by the separate LeRobot process."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from .cp3_raw import check, digest, replay, write_json
from .task import make_model

_model = None


def _run(arg):
    global _model
    if _model is None:
        _model = make_model()
    root, name, stem = arg
    path = root / "index" / f"{name}_readback" / f"{stem}.npy"
    result = replay(_model, root / "raw" / stem, learned=np.load(path), events=True)
    return stem, dict(success=result["success"], tip_mm=result["tip_mm"],
                      seated_ms=result["events"]["events_ms"]["seated"], sha256=digest(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("name", choices=("pilot", "train10", "train100"))
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    root, name = args.root, args.name
    report = json.loads((root / "reports" / f"{name}_readback.json").read_text())
    ids = json.loads((root / "index" / f"{name}.json").read_text())
    check(report["passed"] and len(ids) == report["episodes"], "Run readback first")
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = dict(pool.map(_run, [(root, name, stem) for stem in ids]))
    passed = len(rows) == len(ids) and all(row["success"] for row in rows.values())
    peak = max(row["tip_mm"] for row in rows.values())
    write_json(root / "reports" / f"{name}_physics.json",
               dict(passed=passed, episodes=len(rows), max_tip_mm=peak, cases=rows))
    check(passed, "Exported action replay failed")
    print(f"Replayed {len(rows)} episodes. Peak tip error {peak:.6f} mm")


if __name__ == "__main__":
    main()
