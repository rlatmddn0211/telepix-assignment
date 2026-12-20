"""Read-only audit of published placement banks and trial summaries (standard library)."""

from collections import Counter
import csv
import hashlib
from itertools import combinations
import json
from math import dist
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SUB = RESULTS / "submission"
P2 = RESULTS / "phase2"


def check(ok, context):
    if not ok:
        raise ValueError(context)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit_run(path, placements):
    stats = load(path / "metrics.json")
    table = path / "trials.csv"
    check(sha(table) == stats["trials_sha256"], table)
    with table.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    n = len(rows)
    expected = {p["placement_id"]: p["xy_um"] for p in placements}
    check(n == len(expected) == stats["attempts"] == stats["request_checks"]
          == stats["exact_replays"], path)
    check({r["placement_id"] for r in rows} == expected.keys(), path)
    for row in rows:
        if "x_um" in row:
            check([int(row["x_um"]), int(row["y_um"])] == expected[row["placement_id"]], row)
        check((row["success"] == "1") == (row["terminal"] == "success"), row)
        check(0 < int(row["elapsed_ms"]) <= 18_000, row)
        for chain in (("grasp", "liftoff", "lift", "hold", "transfer"),
                      ("hold", "seat", "release", "retreat", "staged", "strict")):
            times = [int(row[k + "_ms"] or 18_001) for k in chain]
            check(times == sorted(times), row)
        if row["success"] == "1":
            check(bool(row["strict_ms"]), row)
    check(dict(Counter(r["terminal"] for r in rows)) == stats["reasons"], path)
    counts = {key: sum(bool(row[key + "_ms"]) for row in rows) for key in stats["reached"]}
    check(counts == stats["reached"], path)
    check(sum(int(row["success"]) for row in rows) == stats["successes"], path)
    check(sum(int(row["queries"]) for row in rows) == stats["inference_ms"]["n"]
          == stats["render_and_policy_ms"]["n"], path)
    print(f"{path.name:24s} n={n:3d}  grasp={counts['grasp']:2d}  "
          f"hold={counts['hold']:2d}  seat={counts['seat']:2d}  success={stats['successes']}")
    return stats


def main():
    prior = load(P2 / "cp3/summary.json")
    manifest = prior["splits"]
    banks = {}
    for split in ("train", "val", "test"):
        file = SUB / "splits" / f"{split}.json"
        check(sha(file) == manifest["files"][split], file)
        bank = load(file)
        check(len(bank) == manifest["counts"][split], file)
        check(all(r["split"] == split for r in bank), file)
        banks[split] = bank
    xy = [p["xy_um"] for bank in banks.values() for p in bank]
    minimum = min(dist(a, b) for a, b in combinations(xy, 2))
    check(minimum >= manifest["min_um"], "Placement banks overlap")
    print(f"CP3 hashes match, minimum XY separation across 170 placements = {minimum:.2f} um")
    modes = ("exec4_none", "exec4_gripper_pair", "exec1_none",
             "exec1_gripper_exp", "exec1_all_exp")
    val = {mode: audit_run(P2 / "exp4/val20" / mode, banks["val"]) for mode in modes}
    test = audit_run(SUB / "test100", banks["test"])
    cfg = test["config"]
    check(cfg["mode"] == "exec1_all_exp" and cfg["steps"] == 300_000
          and cfg["arm"] == "base" and cfg["execute"] == 1 and cfg["decay"] == .01
          and cfg["ensemble"] == "all_exp" and not cfg["recover"], "Policy setting")
    check(cfg["train_sha256"] == manifest["files"]["train"]
          and cfg["split_sha256"] == manifest["files"]["test"], "Policy placements")
    check(cfg["runner_sha256"] == sha(ROOT / "telepix/cp4_policy.py"), "Controller")
    weights = load(ROOT / "weights/MANIFEST.json")
    check(weights["source"]["sha256"] == cfg["checkpoint"]
          and weights["policy_sha256"] == cfg["policy_sha256"]
          and weights["mode"] == cfg["mode"], "Exported policy metadata")
    selected = val[cfg["mode"]]["config"]
    for key in ("checkpoint", "stats", "runner_sha256", "execute", "ensemble"):
        check(cfg[key] == selected[key], key)
    print("Frozen policy matches validation. CSV totals and stage order verified.")


if __name__ == "__main__":
    main()
