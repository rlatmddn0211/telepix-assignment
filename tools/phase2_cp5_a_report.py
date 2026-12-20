"""Audit and review staged A demonstrations. Never writes an approval or a policy."""
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np

from telepix.cp3_raw import check, digest, write_json
from telepix.phase2 import cp5_a_collect as data, cp5_a_plan as plan
from telepix.phase2.cp5_a_collect import ROOT, v1
from telepix.phase2.cp5_branches import records
from telepix.phase2.cp5_observe import signed
from telepix.phase2.placements import read
from tools.cp5_y_geometry import Wrist
from tools.phase2_cp5_report import frame, write_csv

OUT = Path("results/phase2/cp5/a_v2")


def stage_audit(row, job, t):
    """Check every 1 ms pregrasp sample and stage order independently of aggregate metrics."""
    name = row["id"]
    phases = t["phase"].tolist()
    order = [k for k, _ in groupby(phases)]
    required = ["brake", "clear", "fine", "descend", "close", "grasp", "lift", "hold",
                "transfer", "align", "seat", "release", "retreat", "verify"]
    if "reopen" in phases:
        required.insert(1, "reopen")
    if "coarse" in phases:
        required.insert(required.index("fine"), "coarse")
    check(order == required, "Stage regression: "+name)
    a = data.check_alignment(job, t)
    f, d, c = (phases.index(k) for k in ("fine", "descend", "close"))
    check(a <= f < d < c and f % 4 == d % 4 == 0 and a == row["align_index"], "Stage order")
    z = t["telemetry"]
    check(np.all(z[:50*c, 15] > 0) and not z[:50*c, 16].any(), "Early contact")
    err = z[:,12:14] - z[:,9:11]
    check((max(abs(err[50*a-1])) > plan.COARSE_MM) == (a < f)
          and max(abs(err[50*f-1])) <= plan.COARSE_MM, "Wrong coarse/fine choice")
    segment = z[a*50-1:d*50]
    plan.check_clearance(segment)
    xy = plan.check_center(z[(d-1)*50:c*50])
    check(all(t["ms"][i] in t["query_ms"] for i in (a, f, d))
          and not np.any(t["velocity"][[a,f,d]]) and not t["limited"].any()
          and row["limited_before"] == row["limited_after"] and row["native_replay"]
          and row["inverse"]["limiter"]["limited"] == row["limited_before"]
          and row["elapsed_ms"] == row["inverse"]["elapsed_ms"] <= 18000
          and row["inverse"]["strict_ms"] >= 1000 and row["strict_ms"] >= 1000
          and max(row["max_verify_error_mm"], row["inverse"]["max_verify_error_mm"]) <= .05,
          "Physical contract: "+name)
    values = {key: row[key] for key in ("id","placement_id","variant","radius_mm","fold",
              "branch_ms","elapsed_ms","max_verify_error_mm","inverse_error")}
    values.update(x_um=row["xy_um"][0], y_um=row["xy_um"][1], coarse=a < f,
                  brake_ms=phases.index("reopen" if "reopen" in phases else "clear")*50,
                  align_ms=50*a, fine_ms=50*f, descend_ms=50*d, close_ms=50*c,
                  grasp_ms=row["events_ms"]["grasp"]-row["branch_ms"],
                  max_high_error_mm=float(abs(segment[:,11]-plan.HIGH).max()),
                  min_open_mm=float(segment[:,1].min()), max_descend_error_mm=xy,
                  inverse_hole_mm=row["inverse"]["max_verify_error_mm"])
    for tag, i in (("align",a),("fine",f),("descend",d),("close",c)):
        values[tag+"_x_mm"], values[tag+"_y_mm"] = err[i*50-1].tolist()
    return values


def physical(rows, jobs):
    wrist = Wrist()
    cards, measurements = defaultdict(list), []
    for r in rows:
        name = r["id"]
        folder = ROOT / "branches" / name
        trial = read(folder / "trial.json")
        check(digest(folder/"audit.json") == r["source"] and trial["success"]
              and trial["id"] == name and trial["xy_um"] == r["xy_um"], "Stale branch")
        with np.load(folder/"trace.npz") as trace:
            values = stage_audit(r, jobs[name], trace)
            i = r["align_index"]
            state = trace["state"][i].astype("f4")
            stamp = int(trace["ms"][i])
            img = np.load(folder/"wrist.npy", mmap_mode="r")[i]
            try:
                estimate = float(np.mean(wrist.infer(img, state[:6])))
            except ValueError:
                estimate = None
            values.update(rgb_y_mm=estimate, rgb_correct=estimate is not None and
                          signed(estimate) == signed(values["align_y_mm"]))
            ticks = trace["telemetry"]
            stop = int(values["grasp_ms"])
            lines = [[int(k), *np.round(ticks[k-1,12:15]-ticks[k-1,9:12],3).tolist()]
                     for k in range(50,stop,50)]
        measurements.append(values)
        cards[r["placement_id"]].append(dict(v=values, image=frame(folder, stamp)[1], ticks=lines))
    return cards, measurements


def rollup(items):
    return dict(count=len(items), coarse=sum(v["coarse"] for v in items),
                centered_without_coarse=sum(not v["coarse"] for v in items),
                max_duration_ms=max(v["elapsed_ms"] for v in items),
                max_high_error_mm=max(v["max_high_error_mm"] for v in items),
                min_open_mm=min(v["min_open_mm"] for v in items),
                max_descent_mm=max(v["max_descend_error_mm"] for v in items),
                max_hole_mm=max(v["max_verify_error_mm"] for v in items),
                max_inverse_hole_mm=max(v["inverse_hole_mm"] for v in items),
                max_inverse_error=max(v["inverse_error"] for v in items),
                geometry_covered=sum(v["rgb_y_mm"] is not None for v in items),
                geometry_correct=sum(v["rgb_correct"] for v in items))


def main():
    import json
    from shutil import copyfile
    OUT.mkdir(exist_ok=True, parents=True)
    check(read(ROOT / "protocol.json") == data.protocol(), "Wrong run")
    parents = data.sources()
    design = records(ROOT/"design.jsonl")
    jobs = {j["id"]:j for j in design}
    attempts = records(ROOT/"attempts.jsonl")
    rows = records(ROOT/"physical.jsonl")
    check(len(design) == len(jobs) == len(attempts)
          and set(jobs) == {r["id"] for r in attempts}
          and rows == [r for r in attempts if r["success"] and r["replay_passed"]],
          "Missing cases")
    for r in attempts:
        check(all(r[k] == v for k,v in jobs[r["id"]].items() if k != "reference"), "Wrong job")
    cards, items = physical(rows, jobs)
    sha = digest(ROOT / "physical.jsonl")
    pack = read(ROOT/"dataset/verification.json")
    probe = read(ROOT/"observe/results.json")
    confirm = read(ROOT/"confirmation/results.json")
    act = read(ROOT/"act.json")
    check(pack["passed"] and pack["physical_sha256"] == probe["source_sha256"]
          == confirm["source_sha256"] == act["evidence"]["physical.jsonl"] == sha
          and all(not r["training_eligible"] and r["optimizer_steps"] == 0
                  for r in (pack, probe, confirm, act)), "Inconsistent evidence")
    raw = read(v1.ROOT/"quality.json")
    old = read(v1.ROOT/"diagnostics/observe/results.json")["decisions"]
    check(not old["A_y"]["passed"] and not raw["cp6_ready"] and raw["approved"] == 0,
          "Changed v1 decision")
    matched = read(ROOT/"matched/manifest.json")
    tested = read(ROOT/"observe/matched.json")
    budget = read(ROOT/"confirmation/budget.json")
    keep = {r["id"] for r in records(ROOT/"matched/anchors.jsonl")}
    check(matched["source_verification_sha256"] == digest(ROOT/"dataset/verification.json")
          and matched["anchors_sha256"] == digest(ROOT/"matched/anchors.jsonl")
          and tested["source_sha256"] == budget["physical_sha256"] == sha
          and tested["full_probe_sha256"] == digest(ROOT/"observe/results.json")
          and tested["reserve_sha256"] == budget["confirmation_sha256"] == digest(ROOT/"confirmation/inputs.json")
          and all(set(s["fit_ids"]) == keep for s in tested["stages"].values())
          and matched["groups"] == tested["fit_pairs"]
          and not any(s["training_eligible"] or s["optimizer_steps"] for s in (matched, tested, budget)),
          "Wrong matched view, confirmation or sampling proposal")
    pairs = probe["coverage"]["complete"]
    check(pack["groups"] == len(pairs), "Pair count mismatch")
    origs = [v for v in items if v["variant"] == "original"]
    synthetic = [v for v in items if v["variant"] != "original"]
    planned = Counter(r["radius_mm"] for r in design if r["variant"] == "minus")
    outcome = Counter(t["radius_mm"] for t in pairs)
    report = dict(version="a_v2", approved=0, cp6_ready=False, optimizer_steps=0,
                  reason="Original A_y at handover remains below the CP5 v1 class floor. "
                         "Stage-specific diagnostics are not a substitute admission test.",
                  original_handover_y_recall=old["A_y"]["rgb_state"]["recall"],
                  original_parents=len(parents), planned=len(jobs), attempted=len(attempts),
                  native_ok=sum(r["success"] for r in attempts), inverse_ok=len(rows),
                  failed=[r["id"] for r in attempts if not r["replay_passed"]],
                  original=rollup(origs), synthetic=rollup(synthetic),
                  synthetic_parents=len({v["placement_id"] for v in synthetic}),
                  pairs_designed=planned, pairs_complete=outcome,
                  matched_pairs=matched["groups"], matched_episodes=len(keep), query_count=matched["rows"],
                  reserve_initial=budget["initial_ok"], reserve_post_hoc=budget["revised_ok"],
                  evidence={k:digest(ROOT/k) for k in ("matched/manifest.json", "matched/anchors.jsonl",
                     "observe/matched.json", "confirmation/budget.json", "protocol.json","design.jsonl","attempts.jsonl",
                     "physical.jsonl","dataset/manifest.json","dataset/verification.json",
                     "observe/results.json","confirmation/results.json","act.json")})
    write_json(ROOT/"quality.json", report)
    write_json(OUT/"quality.json", report)
    for src, dst in (("matched/manifest.json","sampling.json"), ("observe/matched.json","matched.json"),
                     ("confirmation/budget.json","budget.json"), ("observe/summary.json","probe.json"), ("confirmation/results.json","reserve.json"),
                     ("dataset/verification.json","dataset.json")):
        copyfile(ROOT / src, OUT / dst)
    write_json(OUT/"act.json", act["summary"])
    scores = {r["id"]:r for r in probe["stages"]["initial"]["observations"]}
    actions = {r["id"]:r for r in act["rows"]}
    for v in items:
        a, s = actions[v["id"]], scores.get(v["id"], {})
        for key in ("unaugmented","augmented"):
            v[key] = s.get(key+"_rgb_state_y")
        v.update(selected=v["id"] in keep,
                 matched=tested["stages"]["initial"]["y"]["predictions"].get(v["id"]))
        v.update(act_y_mm=a["measured"]["delta_mm"][1], act_z_mm=a["measured"]["delta_mm"][2],
                 expert_y_mm=a["teacher"]["delta_mm"][1], expert_z_mm=a["teacher"]["delta_mm"][2])
    write_csv("a_v2/episodes.csv", items)
    content = json.dumps(cards, separators=(",",":"), allow_nan=False).replace("</","<\\/")
    template = Path(__file__).with_suffix(".html").read_text()
    (OUT/"index.html").write_text(template.replace("__DATA__",content))
    print(len(items), "verified continuations,", len(pairs), "complete pairs")


if __name__ == "__main__":
    main()
