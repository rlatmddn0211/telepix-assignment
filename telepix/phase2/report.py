"""Publish only compact evidence. Never read images or positions from validation or test."""

import argparse
from pathlib import Path

import numpy as np

from ..cp3_raw import check, digest, write_json
from .collect import DEV
from .diagnose import analyze, calibrate
from .placements import COUNTS, RESULTS, ROOT, read
from .recorder import fingerprint, load


def summarize(root, subset):
    reports = root / "reports"
    proof = reports / f"{subset}_readback.json"
    raw = read(reports / f"{subset}_native.json")
    exported = read(proof)
    smoke = read(reports / f"{subset}_smoke.json")
    physics = read(reports / f"{subset}_physics.json")
    check(all(result["passed"] for result in (raw, exported, smoke, physics))
          and physics["readback_sha256"] == digest(proof) == smoke["readback_sha256"]
          and smoke["optimizer_steps"] == smoke["nonzero_padded_gradients"] == 0,
          "Evidence mismatch")
    ids = read(root / "index" / f"{subset}.json")
    check(ids == [r["id"] for r in raw["episodes"]] == [r["id"] for r in physics["trials"]]
          and all(r["success"] for r in raw["episodes"]+physics["trials"]), "Incomplete replay")
    for record in physics["trials"]:
        key = record["id"] + ".npy"
        check(record["sha256"] == exported["readback_sha256"][key] ==
              digest(root/"readback"/subset/key), "Readback changed")
    readiness = None
    if subset != DEV:
        readiness = read(reports / f"{subset}_ready.json")
        check(readiness["passed"] and readiness["optimizer_steps"] == 0 and
              all(digest(reports / f"{subset}_{k}.json") == v
                  for k, v in readiness["reports"].items()), "Stale training check")
    return dict(episodes=len(ids), training_eligible=exported["training_eligible"],
                rows=exported["rows"], images_checked=exported["images_checked"],
                native_max_error_mm=max(r["max_verify_error_mm"] for r in raw["episodes"]),
                readback_max_error_mm=physics["max_error_mm"], readback_successes=len(ids),
                max_inverse_error=exported["max_inverse_error"],
                limited_commands=sum(r["limiter"]["limited"] for r in physics["trials"]),
                act=smoke, readiness=readiness)


def publish(root, out):
    limits = calibrate(root)
    write_json(root/"reports/limits.json", limits)
    controls = read(root/"reports/controls_native.json")["episodes"]
    diagnostics = []
    for row in controls:
        r,t = load(root/"raw"/row["id"])
        check(r["files_version"] == fingerprint(), "Unexpected control version")
        diagnostics.append(analyze(r,t,limits))
        if row["id"] == "miss_x":
            check(t["executed_ms"][-1] == 37 and r["elapsed_ms"] == 3337, "Partial stop")
    cases = {q["id"]:q for q in diagnostics}
    for name, reason in (("bias_y", "approach_xy"), ("negative_y", "approach_xy"),
                         ("higher_grip", "excess_closure"), ("open_hand", "closure_missing"),
                         ("high_rail", "fixture_contact")):
        check(cases[name]["hypothesis"] == reason, f"Review diagnosis {name}")
    write_json(out/"diagnostics.json", dict(reference=limits, controls=diagnostics))
    summaries = {name:summarize(root,name) for name in (*COUNTS,DEV)}
    readbacks = read(root/"reports/dev_corrections_physics.json")["trials"]
    corrections = []
    for item in readbacks:
        r,t = load(root/"raw"/item["id"])
        base,old = load(root/"raw"/r["parent_id"])
        ms = r["branch_ms"]
        check(ms in old["query_ms"] and t["ms"][0] == ms == t["rgb_ms"][0] and
              t["signature"][0] == old["signature"][ms//50] and
              r["warmup_steps"] == 0 and r["split"] == "dev" == base["split"]
              and not base["success"] and r["success"] and item["success"], "Branch provenance")
        corrections.append(dict(id=item["id"], parent=base["id"], kind=r["branch_kind"], ms=ms,
                                steps=r["correction_steps"], elapsed_ms=r["elapsed_ms"],
                                original_mm=base["max_verify_error_mm"],
                                native_mm=r["max_verify_error_mm"],
                                readback_mm=item["max_verify_error_mm"], first_frame_preserved=True))
    positions = []
    train = []
    for eid in read(root/"index/train50.json"):
        r,t = load(root/"raw"/eid)
        check(r["files_version"] == fingerprint() and r["split"] == "train", "Unexpected source")
        positions.append(t["qpos"][6,14:16]*1000)
        train.append(dict(id=eid, offset_um=r["xy_um"], elapsed_ms=r["elapsed_ms"],
                          native_mm=r["max_verify_error_mm"], frames=len(t["action"])-6))
    p = np.asarray(positions)
    distances = np.linalg.norm(p[:,None]-p, axis=2)
    np.fill_diagonal(distances,np.inf)
    check(distances.min() >= .5-1e-8, "Duplicate settled training locations")
    summary = dict(scope="Expert simulation and development controls. No learned policy evaluation.",
                   passed=True, optimizer_steps=0, policy_evaluations=0, fps=20, physics_hz=1000,
                   splits=read(root/"splits/manifest.json"), settled_train_min_mm=float(distances.min()),
                   cp2_agree=20, extra_control="negative_y", controls=len(controls),
                   subsets=summaries, corrections=corrections, train=train, physics=fingerprint())
    write_json(out/"summary.json", summary)
    print(f"CP3 PASS: {len(train)} normal, {len(controls)} controls, {len(corrections)} corrections")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=RESULTS)
    publish(**vars(parser.parse_args()))
