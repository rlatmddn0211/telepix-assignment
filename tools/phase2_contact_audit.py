"""Replay CP2 at 1 kHz and audit contact geometry without changing the score.

Run with .venv/bin/python -m tools.phase2_contact_audit. Each trial uses the
published inputs and original meshes. Controls never enter the ten-trial totals.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np

from telepix.build import MODEL
from telepix.control import PlanError, interpolate
from telepix.phase2.bench import HOLES, TARGET, Case, make_bench
from telepix.phase2.scene import MANIFEST, hash_file
from telepix.phase2.trial import Monitor, commands
from telepix.robot import reset, step


def horizontal_overlap(delta, half_axes, size):
    """2D separating-axis test for projected pad boxes vs axis-aligned rectangle.

    The pad projects to a polygon with edges along its three projected local
    axes. Check normals of these edges as well as the two world axes.
    """
    xy = half_axes[..., :2, :]
    hit = (abs(delta) <= size + abs(xy).sum(axis=-1)).all(axis=-1)
    for k in range(3):
        normal = xy[..., ::-1, k] * [-1, 1]
        radius = (abs(normal) * size).sum(axis=-1)
        radius += abs(np.einsum("...i,...ij->...j", normal, xy)).sum(axis=-1)
        hit &= abs((delta * normal).sum(axis=-1)) <= radius + 1e-12
    return hit


def pad_clearances(model, data, pad_ids, samples):
    """Conservative lower bounds relative to actual fixture-top heights."""
    if not samples:
        return {}
    ticks, centers, rotations = zip(*samples)
    centers = np.asarray(centers) * 1000
    axes = np.asarray(rotations).reshape(*centers.shape, 3) * model.geom_size[pad_ids, None, :] * 1000
    zmin = centers[..., 2] - abs(axes[..., 2, :]).sum(axis=-1)
    result = {}
    for prefix, label in (("land_", "frame"), ("rail_", "rail")):
        ids = [i for i in range(model.ngeom) if model.geom(i).name.startswith(prefix)]
        if not ids:
            continue
        surface = data.geom_xpos[ids] * 1000
        extents = model.geom_size[ids] * 1000
        np.testing.assert_allclose(data.geom_xmat[ids], np.tile(np.eye(3).ravel(), (len(ids), 1)))
        top = surface[:, 2] + extents[:, 2]
        np.testing.assert_allclose(top, top[0])
        overlap = np.zeros(zmin.shape, dtype=bool)
        for p, s in zip(surface, extents):
            overlap |= horizontal_overlap(centers[..., :2] - p[:2], axes, s[:2])
        result[label] = {"top_z_mm": float(top[0])}
        for k, side in enumerate(("left", "right")):
            columns = slice(2 * k, 2 * k + 2)
            mask = overlap[:, columns]
            if not mask.any():
                result[label][side] = None
                continue
            gaps = np.where(mask, zmin[:, columns] - top[0], np.inf)
            i, j = np.unravel_index(gaps.argmin(), gaps.shape)
            result[label][side] = {
                "min_mm": float(gaps[i, j]),
                "at_ms": ticks[i],
                "geom": model.geom(pad_ids[2 * k + j]).name,
                "overlap_ms": int(mask.any(axis=1).sum()),
            }
    return result


def replay(row):
    case = Case(**row["parameters"])
    model = make_bench(case, row["offset_mm"], meshes=True, rail_height=row["rail_height_mm"])
    data = reset(model)
    monitor = Monitor(model, case)
    pad_ids = [model.geom(f"{side}_pad{i}").id for side in ("left", "right") for i in (1, 2)]
    pad_samples = []
    faces = np.stack([HOLES - [0, 0, case.half_height], HOLES + [0, 0, case.half_height]])
    peak_error = np.zeros(2)
    samples = verified = 0
    peaks = {}
    failure = None
    phase = "init"
    try:
        plan = commands(model, case, row["offset_mm"], row["aim_error_mm"])
        for phase, last, control in plan:
            for q, g, dq in interpolate(*control):
                step(model, data, q, g, dq)
                mj.mj_forward(model, data)
                samples += 1
                # Observe even the first sample that terminates a failed trial.
                for c in data.contact:
                    depth = -1000 * c.dist
                    if depth <= 0:
                        continue
                    pair = [monitor.names[i] for i in c.geom]
                    if "shaft" in pair and any(x.startswith("rim_") for x in pair):
                        key = "shaft_rim"
                    elif "cap" in pair and any(x.startswith("rim_") for x in pair):
                        key = "cap_rim"
                    elif any(i in monitor.pads for i in c.geom):
                        key = "pad"
                    else:
                        key = "other"
                    if key not in peaks or depth > peaks[key]["mm"]:
                        peaks[key] = {"mm": depth, "pair": pair, "at_ms": samples, "phase": phase}
                if case.solar:
                    pad_samples.append((samples, data.geom_xpos[pad_ids], data.geom_xmat[pad_ids]))
                    if phase == "verify":
                        center = data.body("part").xpos * 1000
                        rot = data.body("part").xmat.reshape(3, 3)
                        xy = center[:2] + faces @ rot.T[:, :2]
                        errors = np.linalg.norm(xy - (TARGET + HOLES[:, :2]), axis=2)
                        peak_error = np.maximum(peak_error, errors.max(axis=1))
                        verified += 1
                monitor.update(data, phase)
            if last:
                monitor.boundary(data, phase)
    except PlanError as exc:
        failure = exc.code

    success = failure is None and monitor.strict == 1000
    if (success, failure, phase) != (row["success"], row["failure"], row["last_stage"]):
        raise AssertionError(f"{case.part}/{row['name']} disagrees with published status")
    np.testing.assert_allclose(
        [samples, monitor.pen], [row["duration_s"] * 1000, row["max_penetration_mm"]], atol=1e-7, rtol=0
    )
    result = {
        "name": row["name"],
        "samples": samples,
        "success": success,
        "failure": failure,
        "last_phase": phase,
        "peak_penetration": peaks,
    }
    if case.solar:
        result["pad_height"] = pad_clearances(model, data, pad_ids, pad_samples)
        result["verify_ms"] = verified
        result["hole_max_mm"] = {"lower": peak_error[0], "upper": peak_error[1]} if verified else None
        result["both_faces_in_tolerance"] = bool(verified == 1000 and peak_error.max() <= case.tolerance)
        if verified and row["max_verify_error_mm"] is not None:
            np.testing.assert_allclose(peak_error[0], row["max_verify_error_mm"], atol=1e-9, rtol=0)
    return result


def audit(path, workers):
    source = json.loads(path.read_text())
    for p in (MODEL, MODEL.with_name("cp2.xml"), MANIFEST, MANIFEST.with_name("inhibit_clamp.json")):
        expected = source["sha256"].get(p.name)
        if expected and hash_file(p) != expected:
            raise ValueError(f"Input changed since the recorded CP2 batch: {p.name}")
    report = {
        "comparison_sha256": hash_file(path),
        "mujoco": mj.__version__,
        "numpy": np.__version__,
        "hz": 1000,
        "scope": "Replay of existing CP2 inputs, no new scored attempts.",
        "pad_height_definition": "Minimum world Z of each pad box minus the fixture top "
        "when that box overlaps the fixture in XY. Conservative lower bound. "
        "Null means no projected overlap. Frame uses the two load-bearing strips.",
        "sensitivity_definition": "Filter recorded successes by a stricter shaft/rim "
        "depth limit without changing contacts or rerunning a stiffer model.",
        "runs": {},
    }
    with ProcessPoolExecutor(workers) as pool:
        for name, original in source["runs"].items():
            trials = list(pool.map(replay, original["trials"]))
            controls = list(pool.map(replay, original["controls"]))
            passed = [row for row in trials if row["success"]]
            if len(trials) != original["attempts"] or len(passed) != original["success"]:
                raise AssertionError(f"Unexpected aggregate for {name}")
            stats = {"attempts": len(trials), "success": len(passed), "replay_matches": True}
            if name == "solar_pcb":
                stats["successes_both_faces"] = sum(x["both_faces_in_tolerance"] for x in passed)
            elif name == "inhibit_pin":
                depths = [x["peak_penetration"].get("shaft_rim", {}).get("mm", 0.0) for x in passed]
                stats["shaft_rim_sensitivity"] = [
                    {"limit_mm": limit, "remaining_successes": sum(d <= limit for d in depths)}
                    for limit in (0.01, 0.0)
                ]
            print(name, stats)
            report["runs"][name] = dict(**stats, trials=trials, controls=controls)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--comparison", type=Path, default=Path("results/phase2/cp2/comparison.json"))
    p.add_argument("--out", type=Path, default=Path("results/phase2/cp2/contact_audit.json"))
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.out.resolve() == args.comparison.resolve():
        p.error("Choose an output separate from comparison.json")
    result = audit(args.comparison, args.workers)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
