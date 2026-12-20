"""Build the local Korean CP5 case review from frozen sim and ACT diagnostic files."""
import base64
import csv
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image

from telepix.cp3_raw import check, digest
from telepix.phase2.cp5_branches import records
from telepix.phase2.cp5_sources import ROOT, PARENTS, NORMALS
from telepix.phase2.placements import read

OUT = Path("results/phase2/cp5")
OBS = ROOT/"diagnostics/observe"
CLIPS = {"train_20_01": "01-A-empty", "train_15_00": "02-A-collision",
         "train_23_00": "03-B-grip", "train_04_01": "04-C-transfer"}


def frame(folder, time):
    with np.load(folder/"trace.npz") as trace:
        i, = np.flatnonzero(trace["rgb_ms"] == time)
    out = []
    for cam in ("external", "wrist"):
        pixels = np.load(folder/(cam+".npy"), mmap_mode="r")[i]
        buf = BytesIO()
        Image.fromarray(pixels).save(buf, format="PNG")
        out.append("data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii"))
    return out


def write_csv(name, rows):
    with (OUT/name).open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    quality = read(ROOT/"quality.json")
    check(all(digest(ROOT/k) == v for k, v in quality["evidence"].items()), "Changed evidence")
    check(not quality["cp6_ready"] and quality["approved"] == 0, "Report is for the v1 decision")
    obs = read(OBS/"results.json")
    diagnoses = obs["decisions"]
    physical = {r["placement_id"]: r for r in records(ROOT/"physical.jsonl")}
    inverse = {r["placement_id"]: r for r in read(ROOT/"diagnostic_replay.json")["episodes"]}
    comparisons = {}
    oof = {}
    for decision, sub in diagnoses.items():
        for row in sub["rgb_state"]["predictions"]:
            if row["source"] == "policy":
                oof[row["placement_id"], decision] = row
            if decision == "A_x" and row["source"] == "expert":
                comparisons[row["placement_id"]] = row["ms"]
    photos, rows = {}, []
    for source in records(ROOT/"candidates.jsonl"):
        p = source["placement_id"]
        actor, normal = PARENTS/"raw"/source["parent_id"], NORMALS/"raw"/p
        r, inv = physical.get(p, {}), inverse.get(p, {})
        w = r.get("window", {})
        with np.load(actor/"trace.npz") as tr:
            ms = r.get("branch_ms", int(tr["query_ms"][-1]))
            t = tr["telemetry"][ms-1]
        tn = comparisons.get(p, {"C": 6650, "B": 4550, "A": 3100}[source["kind"]])
        photos[p] = frame(actor, ms) + frame(normal, tn)
        video = "videos/"+CLIPS[p]+".mp4" if p in CLIPS else ""
        if video:
            check((OUT/video).is_file(), video)
        item = dict(placement=p, kind=source["kind"], group=source["group"],
                    x_mm=source["xy_um"][0]/1000, y_mm=source["xy_um"][1]/1000,
                    original_failure=source["failure"], original_end_ms=source["elapsed_ms"],
                    role=r.get("role","no_signal"), observation_ms=ms,
                    normal_ms=tn, branch_ms=r.get("branch_ms"), signals=" ".join(w.get("signals",[])),
                    gap_mm=round(t[1],4), tcp_to_board_x_mm=round(t[12]-t[9],4),
                    tcp_to_board_y_mm=round(t[13]-t[10],4), h_mm=round(t[11]-t[14],4),
                    first_physical=r.get("success"), elapsed_ms=r.get("elapsed_ms"),
                    max_hole_mm=r.get("max_verify_error_mm"), limited_before=r.get("limited_before"),
                    limited_after=r.get("limited_after"), inverse_pass=inv.get("replay_passed"),
                    inverse_hole_mm=inv.get("max_verify_error_mm"), correction_steps=r.get("correction_steps"),
                    reason=" ".join(obs["branches"][r["id"]]["reasons"]) if r else "no_signal",
                    video=video)
        for key in ("A_x", "A_y", "A_jaw", "B", "C"):
            prediction = oof.get((p,key), {}) if key.startswith(source["kind"]) else {}
            for col in ("label", "predicted"):
                item[key+"_"+col] = prediction.get(col)
        rows.append(item)
    write_csv("placements.csv", rows)
    write_csv("decisions.csv", [dict(decision=k, **r) for k,v in diagnoses.items()
              for r in v["rgb_state"]["predictions"]])
    write_csv("attempts.csv", [{k:r.get(k) for k in ("id","parent_id","placement_id","kind",
              "role","priority","branch_ms","elapsed_ms","success","failure","limited_before",
              "limited_after","correction_steps","max_slip_mm","max_tilt_deg",
              "max_penetration_mm","max_verify_error_mm","source")}
              for r in records(ROOT/"attempts.jsonl")])
    template = Path(__file__).with_suffix(".html").read_text()
    def js(obj):
        return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",",":")).replace("<","\\u003c")
    page = template.replace("__ROWS__", js(rows)).replace("__PHOTOS__", js(photos))
    (OUT/"index.html").write_text(page)
    print("Reviewed",len(rows),"parents and", 4*len(photos), "recorded images")


if __name__ == "__main__":
    main()
