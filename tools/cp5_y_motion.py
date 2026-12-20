"""Compare frozen CP5 Y probe labels with real CP4 control and CP5 teacher motion.

Run from the project root with PYTHONPATH=. .venv/bin/python tools/cp5_y_motion.py.
No policy inference, fitting, rollout changes or training labels are generated.
"""
import csv
import json
from collections import Counter
from pathlib import Path

import mujoco as mj
import numpy as np

from telepix.cp3_raw import check, digest, write_json
from telepix.phase2 import cp5_reserve as reserve, cp5_sources as base, recorder
from telepix.phase2.cp5_observe import PROTOCOL, signed
from telepix.phase2.placements import read

OUT = Path("results/phase2/cp5/y_axis")
PROBE = base.ROOT/"diagnostics/observe/results.json"
RESERVE = reserve.ROOT/"observe/results.json"
STEP = 50
QUEUE = 4


def trajectory(folder, sha):
    """Check the precise trace used, without opening unrelated frames."""
    audit = read(folder/"audit.json")
    check(digest(folder/"audit.json") == sha and
          all(digest(folder/f) == audit["files"][f] for f in ("trial.json", "trace.npz")),
          "Changed trace")
    with np.load(folder/"trace.npz") as f:
        return read(folder/"trial.json"), dict(f)


def delta_fk(model, scratch, q, initial):
    scratch.qpos[:6] = q[:6]
    mj.mj_fwdPosition(model, scratch)
    return float(scratch.site("tcp").xpos[1]*1000 - initial)


def motion(pred, bank, branch):
    pid, ms = pred["placement_id"], pred["ms"]
    original = bank["placements"][pid]
    name = original["parent_id"]
    root = base.PARENTS if branch else reserve.PARENTS
    trial, t = trajectory(root/"raw"/name, original["parent_sha256"])
    check(trial["placement_id"] == pid and trial["policy"]["checkpoint"] == base.CHECKPOINT
          and trial["policy"]["execute"] == QUEUE and trial["kind"] == "policy", "Foreign ACT")
    base.verify_chunks(t)
    sim = recorder.create(trial, log=False)
    i = ms//STEP
    query, = np.flatnonzero(t["query_ms"] == ms)
    check(t["ms"][i] == ms and not t["telemetry"][:ms, 16].any(), "Not a pregrasp query")
    k = min(i + QUEUE, len(t["request"]))
    duration = int(t["ms"][k] - ms)
    full = duration == STEP * QUEUE
    check(full or t["ms"][k] == trial["elapsed_ms"], "Not censored by terminal")
    x0, y0, z0 = t["tcp_m"][i]*1000
    handover = t["telemetry"][ms-1]
    dy = float(handover[13]-y0)
    check(pred["label"] == signed(dy), "Inconsistent Y sign")
    def fk(q):
        return delta_fk(sim.model, sim.data, q, y0)
    check(abs(fk(t["qpos"][i])) < 1e-7, "TCP origin mismatch")
    all_req = t["chunk"][query, :QUEUE]
    series = []
    for step in range(QUEUE):
        idx = i + step
        obs = idx < k
        series.append(dict(step=step+1, request_fk_mm=fk(all_req[step]),
                      executed_ms=int(t["executed_ms"][idx]) if obs else 0,
                      applied_goal_fk_mm=fk(t["action"][idx]) if obs else None,
                      limited_arm=bool(t["limited"][idx, :6].any()) if obs else None,
                      measured_mm=float(t["tcp_m"][idx+1, 1]*1000-y0) if obs else None))
    change = float(t["tcp_m"][k, 1]*1000-y0)
    residual = float(t["telemetry"][ms+duration-1, 13]-y0-change)
    result = dict(cohort="cp5" if branch else "reserve", placement_id=pid, query_ms=ms,
                  y_label=pred["label"], y_probe=pred["predicted"],
                  probe_miss=pred["label"] != pred["predicted"], required_y_mm=dy,
                  required_x_mm=float(handover[12]-x0), gap_mm=float(handover[1]),
                  height_mm=float(z0-handover[14]), failure=trial["failure"],
                  remaining_ms=trial["elapsed_ms"]-ms, observed_ms=duration, full_200ms=full,
                  preceding_50ms_mm=float(y0-t["tcp_m"][i-1, 1]*1000),
                  entered_commands=k-i, arm_limited=sum(r["limited_arm"] for r in series[:k-i]),
                  act_requested_1_mm=series[0]["request_fk_mm"],
                  act_requested_4_mm=series[-1]["request_fk_mm"],
                  act_applied_goal_4_mm=series[-1]["applied_goal_fk_mm"] if full else None,
                  act_measured_until_end_mm=change, act_measured_200ms_mm=change if full else None,
                  act_residual_until_end_mm=residual, y_error_reduced=abs(residual) < abs(dy),
                  x_error_reduced=bool(abs(t["telemetry"][ms+duration-1, 12] -
                                      t["telemetry"][ms+duration-1, 9]) < abs(handover[12]-x0)),
                  act_same_direction=change*dy > 0 if full and signed(dy) != "nominal" else None,
                  achieved_200ms_label=signed(change) if full else None,
                  teacher_measured_200ms_mm=None, teacher_measured_1000ms_mm=None,
                  center_start_ms_after_handover=None, steps_before_center=None,
                  center_abs_ms=None, teacher_at_center_end_mm=None,
                  teacher_center_y_demand_mm=None, brake_ms=None)
    if branch:
        teacher, u = trajectory(base.ROOT/"branches"/branch["id"], branch["source"])
        check(teacher["parent_id"] == name and teacher["success"] and teacher["branch_ms"] == ms
              and u["signature"][0] == t["signature"][i], "Mismatched teacher prefix")
        center = np.flatnonzero(u["phase"] == "center")
        check(len(center) and center[0] >= QUEUE and not u["limited"].any(), "Teacher timing")
        start, end = map(int, (center[0], center[-1]+1))
        y = u["tcp_m"][:, 1]*1000 - y0
        result.update(teacher_measured_200ms_mm=float(y[QUEUE]), teacher_measured_1000ms_mm=float(y[20]),
                      center_start_ms_after_handover=start*STEP, steps_before_center=start,
                      center_abs_ms=ms+start*STEP,
                      teacher_at_center_end_mm=float(y[end]),
                      teacher_center_y_demand_mm=float(dy-y[start]),
                      brake_ms=branch["metrics"]["brake_end_ms"]-ms)
        for j, tick in enumerate(series):
            tick.update(teacher_goal_fk_mm=fk(u["action"][j]), teacher_measured_mm=float(y[j+1]),
                        teacher_phase=str(u["phase"][j]))
    return result, series


def group(rows):
    full = [r for r in rows if r["full_200ms"]]
    directional = [r for r in full if r["y_label"] != "nominal"]
    signed_pass = [r for r in directional if r["act_same_direction"]]
    def med(values):
        return float(np.median(values)) if values else None
    return dict(n=len(rows), full_200ms=len(full), directional_full=len(directional),
                probe_misses_full=sum(r["probe_miss"] for r in full),
                request4_same_sign=sum(r["required_y_mm"]*r["act_requested_4_mm"]>0 for r in directional),
                applied4_same_sign=sum(r["required_y_mm"]*r["act_applied_goal_4_mm"]>0 for r in directional),
                measured_same_sign=len(signed_pass),
                request4_error_reduced=sum(abs(r["act_requested_4_mm"]-r["required_y_mm"]) <
                                           abs(r["required_y_mm"]) for r in full),
                applied4_error_reduced=sum(abs(r["act_applied_goal_4_mm"]-r["required_y_mm"]) <
                                           abs(r["required_y_mm"]) for r in full),
                measured_same_sign_but_overshot_and_worse=sum(not r["y_error_reduced"] for r in signed_pass),
                measured_y_error_reduced=sum(r["y_error_reduced"] for r in full),
                measured_x_error_reduced=sum(r["x_error_reduced"] for r in full),
                abs_y_need_median_mm=med([abs(r["required_y_mm"]) for r in full]),
                abs_y_end_median_mm=med([abs(r["act_residual_until_end_mm"]) for r in full]),
                arm_limited_steps=sum(r["arm_limited"] for r in full),
                large_request_applied_difference=sum(abs(r["act_requested_4_mm"]-
                    r["act_applied_goal_4_mm"]) > 1. for r in full))


def summaries(rows):
    results = {}
    for sign in ("all", "minus", "plus", "nominal"):
        select = [r for r in rows if sign == "all" or r["y_label"] == sign]
        if select:
            results[sign] = dict(all=group(select), probe_correct=group([r for r in select if not r["probe_miss"]]),
                                 probe_wrong=group([r for r in select if r["probe_miss"]]))
    return results


def main():
    obs, confirmation = read(PROBE), read(RESERVE)
    check(obs["protocol"] == PROTOCOL and digest(PROBE) == confirmation["original_sha256"]
          and digest(base.ROOT/"physical.jsonl") == obs["physical_sha256"]
          and digest(reserve.ROOT/"source.json") == confirmation["source_sha256"], "Changed provenance")
    physical = {r["placement_id"]: r for r in map(json.loads, (base.ROOT/"physical.jsonl").read_text().splitlines())
                if r["kind"] == "A" and r["role"] == "recovery"}
    cohorts = {"cp5": [r for r in obs["decisions"]["A_y"]["rgb_state"]["predictions"]
                       if r["source"] == "policy"],
               "reserve": [r for r in confirmation["predictions"] if r["decision"] == "A_y"
                           and r["source"] == "policy" and r["mode"] == "rgb_state"]}
    rows = []
    report = dict(probe_sha256=digest(PROBE), reserve_sha256=digest(RESERVE), checkpoint=base.CHECKPOINT,
                  units="Signed Y change in mm from measured TCP at query. Positive goes toward world +Y.",
                  direction="Initial PCB Y minus TCP Y. Probe labels use ±0.2 mm nominal. Sign tests exclude nominal.",
                  censoring="Only complete 200 ms windows enter motion counts. Remaining chunk targets after a collision are predictions only.",
                  controls="FK of commanded arm targets at 50 ms intervals. Applied goals may differ from measured position.",
                  teacher="Same prefix. First four teacher actions brake, reopen or clear. Centering comes later.",
                  cohorts={}, time_series={})
    for cohort, examples in cohorts.items():
        source = read((base.ROOT if cohort=="cp5" else reserve.ROOT)/"source.json")
        ids = {r["placement_id"] for r in examples}
        check(ids == (set(physical) if cohort=="cp5" else set(confirmation["selected"]))
              and len(ids) == len(examples), "Missing or duplicated observation")
        group_rows = []
        for p in examples:
            entry, series = motion(p, source, physical.get(p["placement_id"]))
            group_rows.append(entry)
            report["time_series"][p["placement_id"]] = series
        report["cohorts"][cohort] = summaries(group_rows)
        rows.extend(group_rows)
    teaching = [r for r in rows if r["cohort"] == "cp5"]
    for name, subset in [("all", teaching), ("misses", [r for r in teaching if r["probe_miss"]])]:
        starts = [r["center_start_ms_after_handover"] for r in subset]
        report["teacher_"+name] = dict(count=len(starts), center_from_ms=min(starts),
            center_to_ms=max(starts), median_ms=float(np.median(starts)),
            first_four_with_center=sum(v<200 for v in starts),
            first_twenty_with_center=sum(v<1000 for v in starts),
            first_twenty_without_center=sum(v>=1000 for v in starts),
            end_center_same_direction=sum(signed(r["teacher_at_center_end_mm"])==r["y_label"] for r in subset),
            first_four_signed_labels=dict(Counter(signed(r["teacher_measured_200ms_mm"]) for r in subset)))
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/"motion.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    report["csv_sha256"] = digest(OUT/"motion.csv")
    write_json(OUT/"motion.json", report)
    print("Verified", len(rows), "motion traces")
    print(report["teacher_all"])


if __name__ == "__main__":
    main()

