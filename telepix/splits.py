"""CP3 deterministic placements and separation after 300 ms of home settling."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import tempfile

import numpy as np


SEED = 20261218
TRAIN10_CELLS = (0, 4, 6, 7, 12, 13, 16, 18, 20, 24)
QUOTAS = {"test": 4, "val": 2, "dev": 2, "train": 20}  # Generation order matters.
CP2_UM = tuple((x, y) for x in range(540000, 660001, 30000)
               for y in range(-190000, -89999, 25000))
PLAN_SHA256 = "97c9c4393de8426f46f310cb325d07d9c56297749d8f7a6b1407cfda48f8870d"
# Pin the per-file checksums too, so a collector can authenticate its own list
# without reading the coordinates of the held-out splits.
FILE_INDEX_SHA256 = "5c7c5a2e1341784064177ed4ce23093848b4568f2db421ed3d92f3a0e1a7675d"
SETTLE_TICKS = 300
MIN_SETTLED_MM = 3.0


def _encode(value):
    return (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()


def _check_file_index(checksums):
    index = json.dumps(checksums, sort_keys=True).encode()
    if sha256(index).hexdigest() != FILE_INDEX_SHA256:
        raise ValueError("CP3 split file checksums differ from the frozen plan")


def generate_splits():
    """Generate the exact rank-major integer plan fixed in docs/CP3.md."""
    rng = np.random.Generator(np.random.PCG64(SEED))
    blocked = list(CP2_UM)
    plan = []
    splits = {name: [] for name in QUOTAS}
    min_d2, max_draws = math.inf, 0
    for split, quota in QUOTAS.items():
        for rank in range(quota):
            for cell in range(25):
                for draws in range(1, 20001):
                    x = int(rng.integers(540000, 564000)) + cell % 5 * 24000
                    y = int(rng.integers(-190000, -170000)) + cell // 5 * 20000
                    d2 = min((x-u)**2 + (y-v)**2 for u, v in blocked)
                    if d2 >= 3100**2:
                        break
                else:
                    raise RuntimeError(f"Placement budget exhausted: {split}, {cell}, {rank}")
                plan.append([split, cell, rank, x, y])
                splits[split].append({
                    "placement_id": f"{split}_{cell:02d}_{rank:02d}",
                    "cell": cell, "rank": rank,
                    "xy_m": [x / 1_000_000, y / 1_000_000], "x_um": x, "y_um": y,
                })
                blocked.append((x, y))
                min_d2 = min(min_d2, d2)
                max_draws = max(draws, max_draws)
    payload = json.dumps(plan, separators=(",", ":")).encode()
    digest = sha256(payload).hexdigest()
    if digest != PLAN_SHA256:
        raise ValueError(f"CP3 placement plan differs from preflight: {digest}")
    return splits, {
        "seed": SEED, "counts": {k: len(v) for k, v in splits.items()},
        "excluded_lattice": len(CP2_UM), "min_distance_mm": math.sqrt(min_d2) / 1000,
        "max_draws_for_one_point": max_draws, "proposed_list_sha256": digest,
    }


def _settled_xy(model, xy):
    """Mirror the expert's 6 open-home intervals without planning or rendering."""
    import mujoco as mj

    from .build import HOME
    from .robot import step
    from .task import reset_task

    data = reset_task(model, xy)
    for _ in range(SETTLE_TICKS):
        step(model, data, HOME, 0.)
        mj.mj_forward(model, data)
    tip = data.body("peg").xpos
    if (data.warning.number.any() or not math.isclose(data.time, .3, abs_tol=1e-9)
            or not np.isfinite(tip).all() or abs(tip[2]) > .0005):
        raise ValueError("Invalid 300 ms home initialization")
    return tip[:2].copy()


def settled_min_distance_mm(model, splits):
    """Check every pair, including CP2 grid points, and return only an aggregate."""
    if model.opt.timestep != .001:
        raise ValueError("CP3 initialization requires 1 ms physics ticks")
    points = [_settled_xy(model, (x / 1_000_000, y / 1_000_000)) for x, y in CP2_UM]
    points.extend(_settled_xy(model, row["xy_m"]) for rows in splits.values() for row in rows)
    points = np.asarray(points)
    i, j = np.triu_indices(len(points), k=1)
    distance = float(np.linalg.norm(points[i] - points[j], axis=1).min() * 1000)
    if not math.isfinite(distance) or distance < MIN_SETTLED_MM:
        raise ValueError(f"Settled placements are too close: {distance:.9f} mm")
    return distance


def prepare_splits(root):
    """Commit all files at once. A repeat run must match the frozen files."""
    import mujoco as mj

    from .task import make_model

    splits, manifest = generate_splits()
    files = {f"{key}.json": _encode(rows) for key, rows in splits.items()}
    checksums = {name: sha256(data).hexdigest() for name, data in files.items()}
    _check_file_index(checksums)
    manifest.update(
        numpy=np.__version__, mujoco=mj.__version__,
        files=checksums,
        settled_count=sum(manifest["counts"].values()) + len(CP2_UM),
        settle_ms=SETTLE_TICKS, required_min_distance_mm=MIN_SETTLED_MM,
        settled_min_distance_mm=settled_min_distance_mm(make_model(), splits),
        passed=True,
    )
    files["manifest.json"] = _encode(manifest)
    root = Path(root)
    destination = root / "splits"
    if destination.exists():
        for name, contents in files.items():
            if (destination / name).read_bytes() != contents:
                raise ValueError(f"Refusing to change frozen splits: {name}")
        return manifest
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root, prefix=".splits-") as tmp:
        staging = Path(tmp) / "splits"
        staging.mkdir()
        for name, contents in files.items():
            (staging / name).write_bytes(contents)
        staging.rename(destination)
    return manifest


def load_split(root, split):
    """Collection only. Do not open or regenerate either evaluation list."""
    if split not in ("train", "dev"):
        raise ValueError("CP3 collection accepts only train or dev")
    directory = Path(root) / "splits"
    manifest = json.loads((directory / "manifest.json").read_bytes())
    distance = manifest["settled_min_distance_mm"]
    if (manifest["proposed_list_sha256"] != PLAN_SHA256 or manifest["seed"] != SEED
            or manifest["counts"] != {name: n * 25 for name, n in QUOTAS.items()}
            or manifest["excluded_lattice"] != len(CP2_UM)
            or manifest["settled_count"] != len(CP2_UM) + sum(manifest["counts"].values())
            or manifest["settle_ms"] != SETTLE_TICKS
            or not math.isfinite(distance) or distance < MIN_SETTLED_MM
            or manifest["passed"] is not True):
        raise ValueError("Unverified CP3 split manifest")
    _check_file_index(manifest["files"])
    name = f"{split}.json"
    payload = (directory / name).read_bytes()
    if sha256(payload).hexdigest() != manifest["files"][name]:
        raise ValueError(f"Checksum mismatch for {name}")
    return json.loads(payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare_splits(args.root), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
