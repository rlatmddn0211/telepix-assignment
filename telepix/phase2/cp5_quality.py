"""Read-only quality checks and paired sampling manifest. Never steps ACT."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from ..cp3_raw import check, digest
from .cp5_branches import jsonlines, records, plan_hash
from .cp5_sources import CHECKPOINT, NORMALS, ROOT, read_candidates
from .placements import freeze, read
from .recorder import load

OBSERVE = ROOT/"diagnostics/observe/results.json"
CHUNK = 20
TARGETS = {"early": 5, "clearance": 5, "both": 10}


def choose(rows):
    """Alternating error signs within each stratum, then balance XY quadrants."""
    use, bins = [], Counter()
    for group, quota in TARGETS.items():
        pool = [r for r in rows if r["kind"] == "A" and r["group"] == group]
        sides = Counter()
        while pool and quota:
            def label(r):
                x, y = r["xy_um"]
                sign = r["window"]["dx_mm"] > 0
                quadrant = x > 0, y > 0
                return sides[sign], bins[quadrant], r["placement_id"]
            item = min(pool, key=label)
            use.append(item)
            pool.remove(item)
            x, y = item["xy_um"]
            bins[x > 0, y > 0] += 1
            sides[item["window"]["dx_mm"] > 0] += 1
            quota -= 1
    return use


def phase(events, ms):
    for k in ("seat", "hold", "lift", "liftoff", "grasp", "touch", "settled"):
        if events.get(k, 18001) <= ms:
            return k
    raise ValueError("Before settle")


def anchors(row, normal):
    """Greedy one-to-one matches within the same board placement and event interval.

    For each correction start, first prefer the closest measured relative TCP height,
    gap and lift, then the earlier control. Never borrow another episode or pad across it.
    The 20% share is a ceiling. No resampling is performed here.
    """
    pid, name = row["placement_id"], row["id"]
    r, child = load(ROOT/"branches"/name)
    e, base = load(NORMALS/"raw"/pid)
    check(e["success"] and e["kind"] == "expert" and e["split"] == "train"
          and e["xy_um"] == r["xy_um"] == row["xy_um"] and r["placement_id"] == pid
          and normal["id"] == pid and normal["source"] == digest(NORMALS/"raw"/pid/"audit.json")
          and normal["length"] == len(base["action"])-6 and normal["raw_start"] == 6,
          "Unpaired normal")
    event = e["events_ms"]
    remaining = set(range(6, len(base["action"])))
    count = r["correction_steps"]
    check(0 < count < len(child["action"]) and r["warmup_steps"] == 0, "Correction bounds")
    def coords(t):
        return np.array([t[11]-t[14], t[1], t[7]])
    out = []
    for i in range(count):
        ms = int(child["ms"][i])
        tag = phase(r["events_ms"], ms)
        valid = min(CHUNK, len(child["action"])-i)
        slots = [j for j in remaining if phase(event, int(base["ms"][j])) == tag
                 and min(CHUNK, len(base["action"])-j) == valid]
        if not slots:
            continue
        # The first telemetry sample of the suffix is at q+1, not q.
        if i == 0:
            from .cp5_sources import PARENTS
            with np.load(PARENTS/"raw"/row["parent_id"]/"trace.npz") as raw:
                current = coords(raw["telemetry"][ms-1])
        else:
            current = coords(child["telemetry"][ms-r["branch_ms"]-1])
        def distance(j):
            vec = coords(base["telemetry"][int(base["ms"][j])-1])
            return float(np.linalg.norm(current - vec)), j
        err, j = min(distance(j) for j in slots)
        remaining.remove(j)
        out.append(dict(id=name, placement_id=pid, correction_start=i, normal_start=j-6,
                        normal_dataset_index=normal["start"]+j-6, phase=tag, valid=valid,
                        correction_tokens=min(valid, count-i), max_uses_per_pass=1,
                        match_distance_mm=err))
    check(out and out[0]["correction_start"] == 0, "Lost handover match")
    return out


def inspect_export(dest, physical):
    path = ROOT/dest
    report = read(path/"verification.json")
    index = read(path/"cp3.json")
    replay = read(ROOT/(dest+"_replay.json"))
    sha = digest(path/"verification.json")
    check(report["passed"] and report["optimizer_steps"] == 0 and report["smoke"]["passed"]
          and report["source_sha256"] == digest(ROOT/"source.json")
          and report["checkpoint_sha256"] == CHECKPOINT and replay["verification_sha256"] == sha
          and report["max_inverse_error"] <= 5e-7 and index["stats"] == read(ROOT/"source.json")["stats"]
          and report["images_checked"] == 2*report["rows"]
          and report["rows"] == report["masks_checked"] == report["actions_checked"],
          "Missing checks or stale normalization")
    check(report["files"] == {str(p.relative_to(path)): digest(p) for p in path.rglob("*")
          if p.is_file() and p != path/"verification.json"}, "Changed export")
    expected = [r["id"] for r in physical]
    check([r["id"] for r in replay["episodes"]] == [r["id"] for r in index["episodes"]]
          == expected and len(set(expected)) == len(expected) == report["episodes"], "Bad index")
    passed = {}
    for row, inv in zip(physical, replay["episodes"], strict=True):
        name = row["id"]
        check(inv["native_sha256"] == digest(ROOT/"branches"/name/"audit.json") == row["source"]
              and inv["readback_sha256"] == report["readback_sha256"][name+".npy"]
              and inv["parent_id"] == row["parent_id"], "Stale replay")
        if inv["replay_passed"]:
            check(inv["success"] and inv["elapsed_ms"] == row["elapsed_ms"] <= 18000
                  and inv["max_verify_error_mm"] <= .05 and inv["strict_ms"] >= 1000
                  and inv["limited_after"] == row["limited_before"] == inv["limited_before"]
                  and inv["max_error"] <= 5e-7, "Invalid inverse replay")
            passed[name] = dict(readback_sha256=inv["readback_sha256"], verification_sha256=sha,
                                replay_passed=True)
    return passed


def check_observability(report, row):
    b = report["branches"][row["id"]]
    expected = {"A": {"A_x", "A_y", "A_jaw"}, "B": {"B"}, "C": {"C"}}[row["kind"]]
    check(set(b["required"]) == expected and b["role"] == row["role"]
          and b["placement_id"] == row["placement_id"] and b["branch_ms"] == row["branch_ms"],
          "Bad decision metadata")
    ok = row["role"] == "recovery"
    for key in expected:
        d = report["decisions"][key]
        m = d["rgb_state"]
        passes = (d["n_recovery"] >= 10 and all(x == 5 for x in d["folds_per_class"].values())
                  and m["complete"] and m["macro_recall"] >= .8 and m["min_recall"] >= .7)
        check(passes == d["passed"], "Inconsistent decision gate")
        ok &= passes
    check(ok == b["passed"], "Inconsistent approval")
    return ok


def quality(publish=False):
    rows = read_candidates()
    candidates = {r["placement_id"]: r for r in rows}
    physical = records(ROOT/"physical.jsonl")
    attempts = records(ROOT/"attempts.jsonl")
    obs = read(OBSERVE)
    check(obs["physical_sha256"] == digest(ROOT/"physical.jsonl") and obs["optimizer_steps"] == 0
          and obs["checkpoint_sha256"] == CHECKPOINT
          and obs["probe_sha256"] == digest(Path(__file__).with_name("cp5_observe.py")),
          "Changed probe")
    passed = inspect_export("diagnostic", physical)
    paired = read(NORMALS/"train50/cp3.json")
    normals = {r["id"]: r for r in paired["episodes"]}
    check(set(normals) == set(candidates) and len(physical) == len({r["parent_id"] for r in physical}),
          "Duplicate parent or unmatched controls")
    valid, matches = [], {}
    for row in physical:
        name, pid = row["id"], row["placement_id"]
        orig = candidates[pid]
        first = next(t for t in attempts if t["success"] and t["placement_id"] == pid)
        check(first == row and row["parent_sha256"] == orig["parent_sha256"]
              and row["planner_sha256"] == plan_hash() and row["window"] in orig["windows"]
              and row["role"] == row["window"]["role"] and row["window"]["eligible"]
              and row["xy_um"] == orig["xy_um"] and row["kind"] == orig["kind"]
              and row["limited_before"] == row["limited_after"] and row["native_replay"]
              and row["max_verify_error_mm"] <= .05 and row["strict_ms"] >= 1000
              and max(row["first_rgb_max_delta"].values()) <= 1, "Unverified physical source")
        if check_observability(obs, row) and name in passed:
            valid.append(row)
        matches[name] = anchors(row, normals[pid])
    chosen = choose(valid)
    diag = ROOT/"diagnostics"
    jsonlines(diag/"paired_controls.jsonl", [m for group in matches.values() for m in group])
    freeze(diag/"selection.json", dict(eligible=[r["id"] for r in valid],
           selected=[r["id"] for r in chosen], target=TARGETS,
           source_sha256=digest(ROOT/"source.json"), observe_sha256=digest(OBSERVE),
           readback_sha256=digest(ROOT/"diagnostic_replay.json")))
    if not publish:
        print(" ".join(r["id"] for r in chosen))
        return
    final = inspect_export("lerobot", chosen) if chosen else {}
    check(len(final) == len(chosen), "Final export requires review")
    approved, matched = [], []
    for r in chosen:
        name = r["id"]
        matched.extend(matches[name])
        approved.append(dict(id=name, placement_id=r["placement_id"], parent_id=r["parent_id"],
                             parent_sha256=r["parent_sha256"], branch_ms=r["branch_ms"],
                             correction_steps=r["correction_steps"], group=r["group"],
                             observe_sha256=digest(OBSERVE), **final[name]))
    jsonlines(ROOT/"matched_anchors.jsonl", matched)
    jsonlines(ROOT/"approved.jsonl", approved)
    checks = ["source.json", "rules.json", "candidates.jsonl", "attempts.jsonl", "physical.jsonl",
              "diagnostics/observe/results.json", "diagnostics/selection.json",
              "diagnostics/paired_controls.jsonl", "diagnostic_replay.json",
              "diagnostic/verification.json", "approved.jsonl", "matched_anchors.jsonl"]
    if approved:
        checks += ["lerobot/verification.json", "lerobot_replay.json"]
    freeze(ROOT/"quality.json", dict(approved=len(approved), matched=len(matched),
           approved_tokens=sum(r["correction_tokens"] for r in matched),
           max_replacements_per_80=16, max_fraction=.20, max_uses_per_pair_per_pass=1,
           cp6_ready=bool(approved), optimizer_steps=0, attempts=len(attempts),
           parents=len(rows), physical=len(physical), readback=len(passed),
           recoveries=sum(r["role"] == "recovery" for r in physical), eligible=len(valid),
           by_type=dict(Counter(r["kind"] for r in physical)),
           diagnostic_matches=sum(map(len, matches.values())),
           evidence={k: digest(ROOT/k) for k in checks},
           code={k: digest(Path(__file__).with_name(k)) for k in
                 ("cp5_plan.py", "cp5_branches.py", "cp5_sources.py", "cp5_export.py",
                  "cp5_observe.py", "cp5_quality.py")}))
    print("Approved", len(approved), "matched", len(matched), "updates", 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true", help="Write the local approval manifest")
    quality(**vars(parser.parse_args()))
