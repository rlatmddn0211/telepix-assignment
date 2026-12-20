"""Summarize the two CP3 expert splits and map initial pin positions."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median

from PIL import Image, ImageDraw

from .cp3_raw import INIT, check, digest, load_trace, verify_files, write_json
from .demo import font
from .splits import PLAN_SHA256, TRAIN10_CELLS, load_split

EVENTS = ("settled", "grasp", "liftoff", "lift", "hold",
          "insert", "depth23", "release", "retreat", "seated")
VIEWS = ("approach", "grasp", "insert", "release")
SPLITS = ("dev", "train")


def _attempts(root):
    """Keep all first attempts, including failures, in the denominator."""
    records = defaultdict(list)
    for line in (root / "attempts.jsonl").read_text().splitlines():
        row = json.loads(line)
        key = row["placement_id"]
        check(row["attempt_id"] == key + "_01", f"Unexpected retry in {key}")
        records[key].append(row)
    for key, log in records.items():
        events = [row["event"] for row in log]
        check(events[:2] == ["reserved", "physics"] and events[-1] == "complete"
              and set(events[2:-1]) <= {"audit_error", "resume_conversion"},
              f"Duplicate, incomplete or out-of-order attempt in {key}")
    return records


def _read(folder, placement, log):
    """Use committed data only. Replays do not add physical attempts."""
    stem = folder.name
    audit = verify_files(folder)
    r, trace = load_trace(folder)
    independent = audit["events"]
    receipt = json.loads((folder / "physics.json").read_text())
    check(all(receipt[k] == audit["sha256"][k] for k in ("trial.json", "trace.npz")),
          f"Original recording changed in {stem}")
    check(r["attempt_id"] == log[0]["attempt_id"] and r["placement_id"] == stem
          and log[1]["success"] == log[-1]["success"] == r["success"]
          and log[1]["failure"] == r["failure"]
          and log[-1]["audit"] == digest(folder / "audit.json"), f"Inconsistent records in {stem}")
    check(r["xy_m"] == placement["xy_m"], f"Initial coordinates changed in {stem}")
    check(audit["n"] == len(trace["action"]), f"Frame count mismatch in {stem}")
    check(independent and independent["success"] == audit["success"] == r["success"],
          f"Physical and independent decisions disagree in {stem}")
    if r["success"]:
        check(set(independent["events_ms"]) == set(EVENTS), f"Missing events in {stem}")
        check(independent["elapsed_ms"] == 50 * audit["n"], f"End time mismatch in {stem}")
    else:
        check(bool(r["failure"]), f"Unexplained failure in {stem}")
    return {
        "id": stem, "attempt_id": r["attempt_id"], "cell": placement["cell"], "rank": placement["rank"],
        "expert_s": receipt["expert_s"], "audit_sha256": log[-1]["audit"],
        "audit_errors": [e["error"] for e in log if e["event"] == "audit_error"],
        "resumed": sum(e["event"] == "resume_conversion" for e in log),
        "xy_mm": [placement["x_um"] / 1000, placement["y_um"] / 1000],
        "success": r["success"], "failure": r["failure"], "detail": r["detail"],
        "last_stage": r["last_stage"], "duration_s": r["duration_s"],
        "independent_failure": independent["failure"], "events_ms": independent["events_ms"],
        "stage_duration_ms": {s["stage"]: round(1000 * (s["end_s"] - s["start_s"]))
                              for s in r["stages"]},
        "metrics": r["metrics"], "visibility_px": audit["visibility"],
        "commands": audit["n"],
        "replay": {k: audit[k] for k in ("qpos", "qvel", "tip_mm", "gap_m", "anchors",
                                         "max_rgb_delta", "render_s", "total_s")},
    }


def _stats(values):
    values = list(values)
    if not values:
        return None
    return {"count": len(values), "min": min(values), "median": median(values), "max": max(values)}


def _summarize(rows):
    n = len(rows)
    passed = [r for r in rows if r["success"]]
    failures = [r for r in rows if not r["success"]]
    cells = []
    for cell in range(25):
        members = [r for r in rows if r["cell"] == cell]
        # A failure before approach or insert has no visibility reading there.
        visible = {}
        for stage, key in (("approach", "external_peg"), ("approach", "margin"),
                           ("insert", "external_socket"), ("insert", "wrist_socket")):
            visible[f"{stage}_{key}"] = min(
                (r["visibility_px"][stage][key] for r in members if stage in r["visibility_px"]),
                default=None)
        cells.append({"cell": cell, "attempts": len(members),
                      "successes": sum(r["success"] for r in members),
                      "min_visibility_px": visible})
    events = {}
    for e in EVENTS:
        times = [r["events_ms"][e] for r in rows if e in r["events_ms"]]
        events[e] = {"count": len(times), "rate": len(times) / n if n else None,
                     "time_ms": _stats(times)}
    return {
        "attempts": n, "successes": len(passed), "rate": len(passed)/n if n else None,
        "failures": len(failures), "failure_counts": dict(Counter(r["failure"] for r in failures)),
        "failure_details": [{k: r[k] for k in ("id", "xy_mm", "duration_s", "last_stage",
                                              "failure", "detail", "independent_failure")}
                            for r in failures],
        "independent_events": events,
        "independent_matches": n,  # Disagreements abort in _read.
        "raw_verified": n,
        "audit_errors": sum(len(r["audit_errors"]) for r in rows),
        "conversion_resumes": sum(r["resumed"] for r in rows),
        "expert_s": _stats(r["expert_s"] for r in rows),
        "cells": cells,
        "visibility_px": {
            stage: {k: _stats(r["visibility_px"][stage][k] for r in rows
                               if stage in r["visibility_px"])
                    for k in ("external_peg", "margin", "external_socket", "wrist_peg", "wrist_socket")}
            for stage in VIEWS},
        "commands": sum(r["commands"] for r in rows),
        "raw_frames_per_camera": sum(r["commands"] for r in rows),
        "episode_commands": _stats(r["commands"] for r in rows),
        "replay": {k: _stats(r["replay"][k] for r in rows) for k in rows[0]["replay"]} if n else {},
        "anchors_per_camera": sum(r["replay"]["anchors"] for r in rows),
        "successful_duration_s": _stats(r["duration_s"] for r in passed),
        "successful_stage_duration_ms": {
            k: _stats(r["stage_duration_ms"][k] for r in passed)
            for k in passed[0]["stage_duration_ms"]} if passed else {},
        "successful_metrics": {k: _stats(r["metrics"][k] for r in passed)
                               for k in passed[0]["metrics"]} if passed else {},
    }


def _selection(root, train):
    valid = {r["id"]: r for r in train if r["success"]}
    indexes, sets = {}, {}
    for count in (10, 100):
        name = f"train{count}"
        path = root / "index" / f"{name}.json"
        if not path.exists():
            continue
        ids = json.loads(path.read_text())
        check(len(ids) == len(set(ids)) == count and set(ids) <= valid.keys(),
              f"Invalid {name} selection")
        cells = Counter(TRAIN10_CELLS) if count == 10 else Counter({c: 4 for c in range(25)})
        check(Counter(valid[i]["cell"] for i in ids) == cells, f"Unbalanced {name}")
        for cell, quota in cells.items():
            ranks = [r["id"] for r in valid.values() if r["cell"] == cell]
            check(set(ranks[:quota]) <= set(ids), f"Skipped prior approval in cell {cell}")
        if count == 100:
            check(ids[:10] == indexes.get("train10"), "Missing nested subset")
        indexes[name] = ids
        lengths = [valid[i]["commands"] - INIT for i in ids]
        sets[name] = {"episodes": len(ids), "rows": sum(lengths),
                      "images": 2 * sum(lengths), "episode_rows": _stats(lengths)}
    for row in train:
        row["selected"] = [name for name, ids in indexes.items() if row["id"] in ids]
    return sets


def coverage(episodes):
    """Two identically scaled views in the robot base frame. No held-out points."""
    ink, panel, line = "#101b29", "#172637", "#425365"
    white, grey, mint, red = "#f2f6fb", "#adc1d8", "#66e6c5", "#ff906d"
    image = Image.new("RGB", (1720, 1000), ink)
    draw = ImageDraw.Draw(image)

    def label(x, y, text, size, color=white, style="", anchor="lm"):
        draw.text((x, y), text, font=font(size, style), fill=color, anchor=anchor)

    def mark(x, y, ok):
        if ok:
            draw.ellipse((x-7, y-7, x+7, y+7), fill=mint, outline=ink, width=2)
        else:
            for dy in (-7, 7):
                draw.line((x-7, y-dy, x+7, y+dy), fill=red, width=5)

    draw.rectangle((44, 37, 51, 76), fill=mint)
    label(72, 58, "CP 03", 24, mint, "-Bold")
    label(196, 58, "Initial pin positions", 38, white, "-Bold")
    label(1674, 57, "A0912  +  2F-85    /    MuJoCo", 22, grey, "-Bold", "rm")
    label(46, 119, "Each point is one expert attempt. Grid cells measure 24 × 20 mm.", 22, grey)
    mark(1258, 119, True)
    label(1281, 119, "Success", 21)
    mark(1440, 119, False)
    failed = sum(not r["success"] for items in episodes.values() for r in items)
    label(1464, 119, f"Failure ({failed})", 21)

    for col, (split, name) in enumerate(zip(SPLITS, ("Development", "Training candidates"))):
        rows = episodes[split]
        left = 44 + 832*col
        x0, y0, scale = left + 98, 301, 5.6
        draw.rounded_rectangle((left, 168, left+800, 949), 20, fill=panel)
        label(left+28, 217, name, 28, white, "-Bold")
        count = sum(r["success"] for r in rows)
        label(left+770, 217, f"{count} / {len(rows)} passed", 23, mint, "-Bold", "rm")
        label(x0-18, y0-36, "Y (mm)", 18, grey, "-Bold", "rm")
        for i in range(6):
            x, y = x0 + round(24*i*scale), y0 + round(20*i*scale)
            draw.line((x, y0, x, y0+560), fill=line, width=2)
            draw.line((x0, y, x0+672, y), fill=line, width=2)
            label(x, y0+588, str(540 + i*24), 19, grey, "Mono", "mm")
            label(x0-18, y, str(-90 - i*20), 19, grey, "Mono", "rm")
        label(x0+336, y0+626, "X (mm)", 18, grey, "-Bold", "mm")
        for row in rows:
            x, y = row["xy_mm"]
            mark(x0 + round((x-540)*scale), y0 + round((-90-y)*scale), row["success"])
    return image


def report(root, out):
    episodes = {}
    attempts = _attempts(root)
    check(set(attempts) == {p.name for p in (root / "raw").iterdir() if p.is_dir()},
          "Raw folders and first attempts differ")
    for split in SPLITS:
        plan = {r["placement_id"]: r for r in load_split(root, split)}
        folders = sorted((root / "raw").glob(f"{split}_*"))
        check({f.name for f in folders} <= plan.keys(), f"Unrecognized {split} placement")
        rows = [_read(f, plan[f.name], attempts[f.name]) for f in folders]
        for cell in range(25):
            ranks = [r["rank"] for r in rows if r["cell"] == cell]
            check(ranks == list(range(len(ranks))), f"Missing {split} rank in cell {cell}")
        if split == "dev":
            check(len(rows) == len(plan) == 50, "Missing first attempts in dev")
        episodes[split] = rows
    check(sum(map(len, episodes.values())) == len(attempts), "Unexpected split in attempts")
    selected = _selection(root, episodes["train"])
    summary = {"plan_sha256": PLAN_SHA256, "selected": selected}
    summary.update({split: _summarize(rows) for split, rows in episodes.items()})
    summary["dev"]["passed"] = summary["dev"]["successes"] >= 45
    write_json(out / "episodes.json", episodes)
    write_json(out / "summary.json", summary)
    coverage(episodes).save(out / "coverage.png")
    for split in SPLITS:
        result = summary[split]
        print(f"{split}: {result['successes']}/{result['attempts']} successful")
    print(f"Saved {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report(args.root, args.out)
