"""Record CP6 diagnostic controls only. Neither training run samples this bank."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np

from ..cp3_raw import CAMS, SHAPE, check, digest
from . import recorder
from .cp5_a_matched import ROOT as RECOVERY
from .cp5_branches import jsonlines, records
from .cp5_quality import CHUNK, phase
from .cp5_sources import NORMALS, PARENTS, TRAIN
from .placements import freeze, read

ROOT = Path("outputs/phase2/cp6/dual100k/controls")


def inputs():
    """Read only the frozen train split and the matching A-v2 view."""
    train = NORMALS / "splits/train.json"
    src, view = RECOVERY / "dataset", RECOVERY / "matched"
    data, matched = read(src / "manifest.json"), read(view / "manifest.json")
    verification = read(src / "verification.json")
    check(digest(train) == TRAIN and verification["passed"]
          and verification["manifest_sha256"] == digest(src / "manifest.json")
          and matched["source_verification_sha256"] == digest(src / "verification.json")
          and matched["source_anchors_sha256"] == data["anchors_sha256"] == digest(src / "anchors.jsonl")
          and matched["anchors_sha256"] == digest(view / "anchors.jsonl")
          and data["physical_sha256"] == digest(RECOVERY / "physical.jsonl"),
          "Changed CP6 control inputs")
    originals = {p["placement_id"]: p for p in read(train)}
    physical = {p["id"]: p for p in records(RECOVERY / "physical.jsonl")}
    anchors = records(src / "anchors.jsonl")
    jobs = {}
    rows = defaultdict(list)
    for item in records(view / "anchors.jsonl"):
        i = item["source_index"]
        check(0 <= i < len(anchors), "Invalid matched index")
        source = anchors[i]
        key = item["id"]
        branch = physical[key]
        pid, xy = branch["placement_id"], branch["xy_um"]
        base = originals[pid]
        original = branch["variant"] == "original"
        check(all(item[k] == source[k] for k in ("id", "index", "stage", "variant"))
              and source["placement_id"] == pid and source["variant"] == branch["variant"]
              and base["split"] == "train" and xy[0] == base["xy_um"][0]
              and (xy == base["xy_um"]) == original and branch["success"] and branch["replay_passed"],
              "Inconsistent CP5 control provenance")
        jobs[key] = base if original else dict(placement_id="control_" + key,
                                              split="dev", xy_um=xy)
        rows[key].append(dict(source, source_index=i))
    check(len(jobs) == len({tuple(p["xy_um"]) for p in jobs.values()}) == 264
          and sum(p["split"] == "dev" for p in jobs.values()) == 224,
          "Wrong control cohort")
    return jobs, rows, physical


def location(job):
    return (NORMALS if job["split"] == "train" else ROOT) / "raw" / job["placement_id"]


def generate(job):
    if job["split"] == "dev":
        recorder.collect(ROOT, recorder.metadata(job), render=True)
    result = recorder.verify(location(job))
    check(all(result[k] == v for k, v in recorder.metadata(job).items()), "Wrong expert")
    return dict(job, success=result["success"], failure=result["failure"],
                audit_sha256=digest(location(job) / "audit.json"))


def record_all(workers):
    jobs, _, _ = inputs()
    start = monotonic()
    print(f"Recording {len(jobs)} controls using {workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        outcomes = []
        for i, result in enumerate(pool.map(generate, jobs.values()), 1):
            outcomes.append(result)
            if not result["success"] or i % 8 == 0:
                print(i, f"{monotonic()-start:.1f}s", result, flush=True)
    jsonlines(ROOT / "episodes.jsonl", outcomes)
    check(all(r["success"] for r in outcomes), "Expert failures")


def coords(sample, ms):
    check(sample[0] == ms, "Misaligned control telemetry")
    return np.array([sample[11] - sample[14], sample[1], sample[7]])


def assign(queries, candidates):
    """CP5 rule. Match once per episode at the same event phase and token count."""
    available = defaultdict(dict)
    for j, tag, valid, xyz in candidates:
        available[tag, valid][j] = xyz
    for row, tag, current in queries:
        pool = available[tag, row["valid"]]
        check(bool(pool), f"No control for source {row['source_index']}")
        distance, j = min((float(np.linalg.norm(current - v)), j) for j, v in pool.items())
        yield row, tag, j, distance, (current - pool.pop(j)).tolist()


def match_episode(args):
    job, branch, rows, audit = args
    raw = location(job)
    folder = RECOVERY / "branches" / branch["id"]
    check(digest(raw / "audit.json") == audit and digest(folder / "audit.json") == branch["source"],
          "Changed source or control")
    control, base = recorder.load(raw)
    recovery, child = recorder.load(folder)
    check(all(control[k] == v for k, v in recorder.metadata(job).items())
          and all(control[k] == recovery[k] for k in ("case", "rail_mm", "xy_um", "split", "files_version"))
          and control["success"] and control["strict_ms"] >= 1000
          and control["max_verify_error_mm"] <= .05 and recovery["success"]
          and np.array_equal(base["rgb_ms"], base["ms"][:-1]), "Invalid normal")
    n = len(base["action"])
    for camera in CAMS:
        rgb = np.load(raw / (camera + ".npy"), mmap_mode="r")
        check(rgb.shape == (n, *SHAPE) and rgb.dtype == np.uint8, "Bad RGB")
    warmup = control["warmup_steps"]
    candidates = []
    for j in range(warmup, n):
        ms = int(base["ms"][j])
        tag = phase(control["events_ms"], ms)
        point = coords(base["telemetry"][ms - 1], ms)
        candidates.append((j, tag, min(CHUNK, n - j), point))

    queries = []
    for r in rows:
        i, ms = r["index"], r["ms"]
        check(ms == child["ms"][i] and ms in child["query_ms"] and child["phase"][i] == r["phase"]
              and min(CHUNK, len(child["action"]) - i) == r["valid"], "Invalid correction query")
        if i == 0:
            # The first stored suffix telemetry sample is 1 ms AFTER handover.
            check(branch["variant"] == "original", "Synthetic reset has no recorded prior")
            parent = PARENTS / "raw" / branch["parent_id"]
            check(digest(parent / "audit.json") == branch["parent_sha256"], "Changed ACT parent")
            _, trace = recorder.load(parent)
            check(trace["signature"][ms // 50] == child["signature"][0], "Wrong handover")
            sample = trace["telemetry"][ms - 1]
        else:
            sample = child["telemetry"][ms - recovery["branch_ms"] - 1]
        queries.append((r, phase(recovery["events_ms"], ms), coords(sample, ms)))

    out = []
    for r, tag, j, distance, delta in assign(queries, candidates):
        out.append(dict(source_index=r["source_index"], id=r["id"], stage=r["stage"],
                        correction_start=r["index"], variant=r["variant"], xy_um=job["xy_um"],
                        normal_id=control["id"], split=control["split"], normal_raw_index=j,
                        normal_start=j - warmup, normal_ms=int(base["ms"][j]), phase=tag,
                        valid=r["valid"], match_distance_mm=distance, height_delta_mm=delta[0],
                        gap_delta_mm=delta[1], lift_delta_mm=delta[2]))
    return out


def match_all(workers):
    jobs, by_id, physical = inputs()
    audits = {r["placement_id"]: r["audit_sha256"] for r in records(ROOT / "episodes.jsonl")}
    work = [(job, physical[key], by_id[key], audits[job["placement_id"]])
            for key, job in jobs.items()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for group in pool.map(match_episode, work) for r in group]
    rows.sort(key=lambda r: r["source_index"])
    check(len({r["source_index"] for r in rows}) == len(rows) == 1632
          and len({(r["normal_id"], r["normal_raw_index"]) for r in rows}) == len(rows),
          "Missing or reused control")
    jsonlines(ROOT / "anchors.jsonl", rows)
    report = dict(episodes=len(jobs), controls_by_split=Counter(r["split"] for r in jobs.values()),
                  rows=len(rows), phases=Counter(r["phase"] for r in rows),
                  valid_tokens=sorted(set(r["valid"] for r in rows)),
                  training_eligible=False, optimizer_steps=0,
                  median_abs_height_mm=float(np.median([abs(r["height_delta_mm"]) for r in rows])),
                  p95_abs_height_mm=float(np.percentile([abs(r["height_delta_mm"]) for r in rows], 95)),
                  source_sha256=digest(RECOVERY / "matched/anchors.jsonl"),
                  episodes_sha256=digest(ROOT / "episodes.jsonl"),
                  anchors_sha256=digest(ROOT / "anchors.jsonl"), code_sha256=digest(__file__))
    freeze(ROOT / "manifest.json", report)
    print(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--match-only", action="store_true")
    args = parser.parse_args()
    if not args.match_only:
        record_all(args.workers)
    match_all(args.workers)


if __name__ == "__main__":
    main()

