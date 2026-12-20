"""Make the offline Y case viewer and matched, time-resolved diagnostic counts."""
import csv
import json
from pathlib import Path
from statistics import median

from telepix.cp3_raw import check, digest, write_json
from telepix.phase2.cp5_sources import CHECKPOINT, ROOT, PARENTS
from telepix.phase2.placements import read
from tools.cp5_y_geometry import OUT, ORIGINAL_SHA
from tools.phase2_cp5_report import frame


def by_id(rows):
    result = {v["placement_id"]: v for v in rows}
    check(len(result) == len(rows) == 40, "Duplicate or missing CP5 position")
    return result


def followup(rows, before):
    # A failure exactly at a boundary is present in the physical samples,
    # but does not count as a surviving trial.
    series = []
    for ms in range(200, 1001, 200):
        active = [(r, t) for r in rows for t in r["trace"] if t["ms"] == ms]
        failed = sum(bool(r["trace"][-1]["failure"]) and r["trace"][-1]["ms"] <= ms
                     for r in rows)
        check(sum(not t["failure"] for _, t in active) + failed == len(rows),
              "Incomplete trace or unexplained early stop")
        record = dict(ms=ms, observed=len(active), failures_through_ms=failed)
        for role, key, h in (("act", "tcp_to_pcb_y_mm", "h_mm"),
                             ("teacher", "teacher_y_mm", "teacher_h_mm")):
            record[role] = dict(
                reduced=sum(abs(t[key]) < abs(r["required_mm"][1]) for r, t in active),
                within_02=sum(abs(t[key]) <= .2 for _, t in active),
                median_abs_y_mm=median(abs(t[key]) for _, t in active),
                median_h_mm=median(t[h] for _, t in active))
        series.append(record)
    matched = [r for r in rows if before[r["placement_id"]]["full_200ms"] == "True"]
    tally = {"both": 0, "before_only": 0, "after_only": 0, "neither": 0}
    for r in matched:
        old = before[r["placement_id"]]["y_error_reduced"] == "True"
        new = abs(r["trace"][0]["tcp_to_pcb_y_mm"]) < abs(r["required_mm"][1])
        tally[(("neither", "after_only"), ("before_only", "both"))[old][new]] += 1
    return dict(complete_pairs=len(matched), improvement=tally, series=series)


def matched_pairs(trials, grid_trials):
    """Retain a location only when all four 200 ms branches ran to completion."""
    result = {}
    for radius in trials:
        a, b = trials[radius], grid_trials[radius]

        def complete(pair):
            return not pair["skip"] and all(pair[key]["observed_ms"] == 200
                                           for key in ("minus", "plus"))

        def reduced(pair, key):
            return all(abs(pair[k]["needed_y_mm"] - pair[k][key]) < abs(pair[k]["needed_y_mm"])
                       for k in ("minus", "plus"))

        ids = sorted(pid for pid in a if complete(a[pid]) and complete(b[pid]))
        record = dict(n=len(ids), positions=ids)
        for name, items in (("handover", a), ("after_expert", b)):
            rows = [items[pid] for pid in ids]
            record[name] = dict(probe_both=sum(all(r[k]["probe"] == k for k in ("minus", "plus"))
                                               for r in rows),
                                both_reduce_error={k: sum(reduced(r, k) for r in rows)
                                                   for k in ("requested_mm", "applied_mm", "measured_mm")})
        result[str(radius)] = record
    return result


def table(name, **filters):
    with (OUT / name).open(encoding="utf-8-sig", newline="") as file:
        return by_id([x for x in csv.DictReader(file)
                      if all(x[k] == v for k, v in filters.items())])


def main():
    quality = read(ROOT / "quality.json")
    check(quality["approved"] == 0 and not quality["cp6_ready"], "Expected CP5 v1")
    for key, folder in (("evidence", ROOT), ("code", Path("telepix/phase2"))):
        check(all(digest(folder / f) == sha for f, sha in quality[key].items()), key)
    motion, timing, resume, pairs = (read(OUT / (k + ".json"))
                                     for k in ("motion", "timing", "resume", "paired"))
    check(motion["checkpoint"] == resume["checkpoint"] == pairs["policy_sha256"] == CHECKPOINT
          and motion["probe_sha256"] == ORIGINAL_SHA
          and motion["csv_sha256"] == digest(OUT / "motion.csv"), "Wrong inputs")
    before = table("motion.csv", cohort="cp5")
    geometry = table("rgb_geometry.csv", bank="train", source="policy")
    grid = by_id(timing["grid"]["pairs"])
    later = by_id(resume["rows"])
    trials = {k: by_id([r for r in pairs["rows"] if r["radius"] == k]) for k in (1, 4)}
    post = read(OUT / "grid_paired.json")
    check(post["resume_sha256"] == digest(OUT / "resume.json")
          and post["timing_sha256"] == digest(OUT / "timing.json")
          and post["variant_sha256"] == pairs["code_sha256"]
          and post["policy_sha256"] == CHECKPOINT, "Wrong grid data")
    grid_trials = {k: by_id([r for r in post["rows"] if r["radius"] == k]) for k in (1, 4)}
    items = {}
    for pid, row in before.items():
        t, g, run = int(row["query_ms"]), grid[pid], later[pid]
        check(t == g["handover_ms"] == int(geometry[pid]["ms"])
              and g["correction"]["ms"] == run["grid_ms"]
              and g["correction"]["label"] == run["y_class"]
              and abs(g["correction"]["target_y_mm"] - run["required_mm"][1]) < 1e-6
              and g["original_prediction"] == row["y_probe"]
              and g["original_label"] == row["y_label"]
              and all(x[pid]["ms"] == t for x in trials.values())
              and all(x[pid]["ms"] == run["grid_ms"] for x in grid_trials.values()), pid)
        items[pid] = dict(before=row, y_rgb=geometry[pid]["estimate_y_mm"],
                          ticks=motion["time_series"][pid], later=run,
                          pairs={k: values[pid] for k, values in trials.items()},
                          post={k: values[pid] for k, values in grid_trials.items()},
                          wrist=frame(PARENTS / "raw" / ("act_" + pid), t)[1])
    report = followup(resume["rows"], before)
    report["matched_pairs"] = matched_pairs(trials, grid_trials)
    write_json(OUT / "followup.json", dict(analysis_only=True, optimizer_steps=0,
               source_sha256=digest(OUT / "resume.json"), **report))
    template = Path(__file__).with_suffix(".html").read_text()
    text = json.dumps(items, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    (OUT / "index.html").write_text(template.replace("__CASES__", text))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
