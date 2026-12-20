"""Record engineering judgements separately from measured CP2 results."""

import argparse
import csv
import json
from pathlib import Path

from telepix.phase2.scene import PARTS

# Scores are ordinal engineering judgments explained in docs/PHASE2_CP2_RESULTS.md.
# Group / criterion / maximum / solar / pin. Trials are scored from actual outcomes.
RUBRIC = [
    ("learning", "precision", 10, 2, 2),
    ("learning", "curriculum", 10, 4, 3),
    ("learning", "visibility", 5, 5, 1),
    ("learning", "motion", 10, 4, 3),
    ("physical", "grasp", 10, 2, 3),
    ("physical", "transport", 5, 4, 2),
    ("physical", "release", 10, 5, 3),
    ("physical", "trials", 5, None, None),
    ("reuse", "control", 10, 5, 4),
    ("reuse", "cost", 5, 4, 3),
    ("relevance", "assembly", 10, 4, 4),
    ("presentation", "clarity", 10, 5, 3),
]
EXCLUDED = {
    "end_cap": "Both principal planar widths exceed the open gap",
    "card_wedge": "0.6 mm nominal end space vs 8 mm pad in end-grasp orientation",
    "card": "Both principal planar widths exceed the open gap",
}


def score(part, runs):
    if part in EXCLUDED:
        return {"status": "screened_out", "reason": EXCLUDED[part], "points": {}, "total": None}
    row = runs[part]
    if row["attempts"] != 10 or row["success"] != sum(r["success"] for r in row["trials"]):
        raise ValueError("Expected a complete ten-position trial set")
    marks, points = {}, {}
    for group, criterion, maximum, panel_mark, pin_mark in RUBRIC:
        mark = panel_mark if part == "solar_pcb" else pin_mark
        if criterion == "trials":
            mark = sum(row["success"] >= n for n in [1, 4, 7, 9, 10])
        marks[criterion] = mark
        points[group] = points.get(group, 0) + maximum * mark / 5
    total = sum(points.values())
    return {
        "status": "assessed",
        "marks": marks,
        "points": points,
        "total": total,
        "eligible": total >= 75 and row["success"] >= 9,
    }


def rank(folder):
    runs = json.loads((folder / "comparison.json").read_text())["runs"]
    camera = json.loads((folder / "visibility" / "visibility.json").read_text())["parts"]
    results = {}
    for part in PARTS:
        data = score(part, runs)
        ref = json.loads((folder.parent / "cp1" / part / "measurements.json").read_text())
        data["one_side_mm"] = min(ref["centered"]["left_mm"], ref["centered"]["right_mm"])
        data["wrist_pixels"] = camera[part]["descend"]["wrist"]["pixels"]
        data["successes_of_10"] = runs.get(part, {}).get("success")
        results[part] = data
    eligible = [part for part in PARTS if results[part].get("eligible")]
    winner = max(eligible, key=lambda part: results[part]["total"], default=None)
    with (folder / "ranking.csv").open("w", newline="") as f:
        fields = [
            "part",
            "status",
            "one_side_mm",
            "wrist_pixels",
            "successes_of_10",
            "learning",
            "physical",
            "reuse",
            "relevance",
            "presentation",
            "total",
            "reason",
        ]
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for part, data in results.items():
            w.writerow(dict(part=part, **data, **data["points"]))
    output = {
        "recommended": winner,
        "rubric": RUBRIC,
        "parts": results,
        "scope": "Manual technical marks 0 to 5, chance of ACT success not estimated.",
    }
    (folder / "ranking.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(winner, {name: result["total"] for name, result in results.items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("results/phase2/cp2"))
    rank(cli.parse_args().root)
