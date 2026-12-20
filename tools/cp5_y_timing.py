"""Compare Y decisions at ACT handover and at the later expert recentering.

The latter observations are from new expert trajectories. They include the
effects of braking, reopening, and clearance, so they cannot be used at the
original ACT handover. This analysis makes no admission or policy changes.
Run from repo root: .venv-act/bin/python -m tools.cp5_y_timing
"""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from telepix.cp3_raw import check, digest, write_json
from telepix.phase2 import cp5_observe as obs
from telepix.phase2.cp5_confirm import ORIGINAL_SHA
from telepix.phase2.cp5_sources import ROOT, NORMALS
from telepix.phase2.placements import read
from telepix.phase2.recorder import load
from tools import cp5_y_geometry

OUT = Path("results/phase2/cp5/y_axis/timing.json")
LABELS = obs.LABELS["A_y"]


def observe(folder, data, start, at, wrist):
    i, = np.flatnonzero(data["ms"] == at)
    j, = np.flatnonzero(data["rgb_ms"] == at)
    check(at > start and data["telemetry"][at-start-1, 0] == at, "Timing")
    t = data["telemetry"][at-start-1]
    state = data["state"][i].astype(np.float32)
    image = np.load(folder/"wrist.npy", mmap_mode="r")[j]
    guess, issue = None, None
    try:
        guess = float(np.mean(wrist.infer(image, state[:6])))
    except ValueError as exc:
        issue = str(exc)
    dy = float(t[13]-t[10])
    return (int(j), state), dict(ms=int(at), gap_mm=float(t[1]), h_mm=float(t[11]-t[14]),
           target_y_mm=dy, label=obs.signed(dy), estimated_y_mm=guess,
           geometric=obs.signed(guess) if guess is not None else None, geometric_error=issue)


def collect(report):
    source = read(ROOT/"source.json")["placements"]
    check(digest(ROOT/"physical.jsonl") == report["physical_sha256"], "Changed original")
    rows = [json.loads(s) for s in (ROOT/"physical.jsonl").read_text().splitlines()]
    rows = [r for r in rows if r["kind"] == "A" and r["role"] == "recovery"]
    baseline = report["decisions"]["A_y"]["rgb_state"]["predictions"]
    originals = {r["placement_id"]: r for r in baseline if r["source"] == "policy"}
    check(len(rows) == 40 and set(originals) == {r["placement_id"] for r in rows}, "Cohort")
    paths, features, samples = {}, {}, {"grid": [], "center": []}
    wrist = cp5_y_geometry.Wrist()
    for row in rows:
        pid, start = row["placement_id"], row["branch_ms"]
        branch, expert = ROOT/"branches"/row["id"], NORMALS/"raw"/pid
        check(digest(branch/"audit.json") == row["source"]
              and digest(expert/"audit.json") == source[pid]["expert_sha256"], "Trace hash")
        meta, child = load(branch)
        ctrl, normal = load(expert)
        check(meta["success"] and ctrl["success"] and meta["branch_ms"] == start
              and originals[pid]["ms"] == start and meta["placement_id"] == ctrl["id"] == pid
              and meta["xy_um"] == ctrl["xy_um"] == row["xy_um"], "Unmatched position")
        center = int(child["ms"][np.flatnonzero(child["phase"] == "center")[0]])
        grid = int(child["query_ms"][child["query_ms"] <= center][-1])
        check(0 <= center-grid < 200 and (grid-start) % 200 == 0, "Incorrect query grid")
        stamps = normal["ms"][:-1][normal["phase"] == "descend"]
        h = normal["telemetry"][stamps-1, 11]-normal["telemetry"][stamps-1, 14]
        for key, ms in (("grid", grid), ("center", center)):
            summary = dict(placement_id=pid, fold=report["folds"][pid], handover_ms=start,
                           center_ms=center, delay_ms=ms-start,
                           original_label=originals[pid]["label"],
                           original_prediction=originals[pid]["predicted"])
            for src, path, data in (("correction", branch, child), ("expert", expert, normal)):
                at = ms if src == "correction" else int(stamps[np.argmin(abs(h-summary["correction"]["h_mm"]))])
                value, details = observe(path, data, start if src == "correction" else 0, at, wrist)
                paths[pid, src] = path
                features[pid, src, at] = value
                summary[src] = details
            check(summary["expert"]["label"] == "nominal", "Matched expert not centered")
            samples[key].append(summary)
    return paths, features, samples


def summarize(pairs, arrays, indices, folds):
    data, refs = [], []
    for pair in pairs:
        for role in ("correction", "expert"):
            x = pair[role]
            refs.append(x)
            data.append(("A_y", (pair["placement_id"], role, x["ms"]), x["label"]))
    assessments = {}
    for name, inputs in (("rgb_state", arrays), ("state", arrays[:1])):
        r = obs.probe(data, indices, inputs, folds, LABELS)
        check(r["complete"], "Missing fold in time probe")
        assessments[name] = {k:r[k] for k in ("confusion", "raw_confusion", "recall", "macro_recall",
                                               "min_recall", "errors")}
        for pred, x in zip(r["predictions"], refs, strict=True):
            check(pred["ms"] == x["ms"] and pred["label"] == x["label"], "Shifted observation")
            x[name] = pred["predicted"]
    for role in ("correction", "expert"):
        rows = [p[role] for p in pairs]
        by_label = {}
        for cls in LABELS:
            sub = [x for x in rows if x["label"] == cls]
            by_label[cls] = dict(n=len(sub), **{k:sum(x[k] == x["label"] for x in sub)
                    for k in ("rgb_state", "state", "geometric")})
        errs = [abs(x["estimated_y_mm"]-x["target_y_mm"]) for x in rows if x["geometric"] is not None]
        assessments[role] = dict(positions=len(rows), by_label=by_label,
                                 geometric_coverage=len(errs), geometric_mae_mm=float(np.mean(errs)))
    assessments["changed_labels"] = [p["placement_id"] for p in pairs
                                    if p["original_label"] != p["correction"]["label"]]
    assessments["old_misses_now_correct"] = [p["placement_id"] for p in pairs
             if p["original_label"] != p["original_prediction"]
             and p["correction"]["label"] == p["correction"]["rgb_state"]]
    assessments["original_hits_now_wrong"] = [p["placement_id"] for p in pairs
             if p["original_label"] == p["original_prediction"]
             and p["correction"]["label"] != p["correction"]["rgb_state"]]
    assessments["delay_ms"] = dict(Counter(str(p["delay_ms"]) for p in pairs))
    assessments["control_times_ms"] = dict(Counter(str(p["expert"]["ms"]) for p in pairs))
    assessments["pairs"] = pairs
    return assessments


def cross_time(report, samples, arrays, index, mode="rgb_state"):
    """Hold the fold's fitted coefficients fixed while changing time of observation."""
    folder = ROOT / "diagnostics/observe"
    bank = read(folder / "bank.json")
    check(digest(folder / "bank.json") == report["bank_sha256"]
          and digest(folder / "features.npz") == bank["sha256"], "Changed original features")
    orig = report["decisions"]["A_y"]["rgb_state"]["predictions"]
    ids = {tuple(k): i for i, k in enumerate(bank["keys"])}
    base = [ids[r["placement_id"], r["source"], r["ms"]] for r in orig]
    with np.load(folder / "features.npz") as f:
        blocks = {"handover": [f[k][base] for k in ("state", *obs.CAMS)]}
    labels = {"handover": [r["label"] for r in orig]}
    reference = {"handover": [r["predicted"] for r in orig]}
    positions = np.array([r["placement_id"] for r in orig])
    folds = np.array([r["fold"] for r in orig])
    keep = np.array([r["source"] == "policy" for r in orig])
    for when, pairs in samples.items():
        keys = [(p["placement_id"], role, p[role])
                for p in pairs for role in ("correction", "expert")]
        check([k[0] for k in keys] == positions.tolist(), "Mismatched cross-time rows")
        take = [index[pid, role, x["ms"]] for pid, role, x in keys]
        blocks[when] = [a[take] for a in arrays]
        labels[when] = [x["label"] for _, _, x in keys]
        reference[when] = [x["rgb_state"] for _, _, x in keys]
    keep_indices = {"rgb_state": (0, 1, 2), "state": (0,), "rgb": (1, 2),
                    "joints_rgb": (0, 1, 2)}[mode]
    for when, vals in blocks.items():
        blocks[when] = [vals[i][:, :6] if i == 0 and mode == "joints_rgb" else vals[i]
                        for i in keep_indices]
    out = {}
    for fit, inputs in blocks.items():
        y = np.array([LABELS.index(k) for k in labels[fit]])
        scores = {k: np.full((len(y), 3), np.nan) for k in blocks}
        for fold in range(obs.N):
            train, test = folds != fold, folds == fold
            check(not set(positions[train]).intersection(positions[test]), "Placement leak")
            w = obs.weights(positions[train], y[train])
            w /= np.bincount(y[train], weights=w)[y[train]]
            w *= len(w)/w.sum()
            gram = np.ones((train.sum(), train.sum()))
            query = {key: np.ones((test.sum(), train.sum())) for key in blocks}
            for i, x in enumerate(inputs):
                X = x[train].astype(float)
                mu = X.mean(0)
                std = np.maximum(1e-6, X.std(0)) if keep_indices[i] == 0 else 1.
                u = (X - mu)/std
                scale = max(np.linalg.norm(u)/np.sqrt(len(u)), 1e-6)
                u /= scale
                gram += (u @ u.T)/len(inputs)
                for key, data in blocks.items():
                    query[key] += ((data[i][test]-mu)/std/scale @ u.T)/len(inputs)
            dual = np.linalg.solve(gram + np.diag(obs.PROTOCOL["ridge"]/w), np.eye(3)[y[train]])
            for key in blocks:
                scores[key][test] = query[key] @ dual
        out[fit] = {}
        for test, s in scores.items():
            check(np.isfinite(s).all(), "Incomplete cross-time predictions")
            pred = np.array(LABELS)[s.argmax(1)]
            if fit == test and mode == "rgb_state":
                check(pred.tolist() == reference[fit], "Same-time score mismatch")
            truth = np.asarray(labels[test])
            out[fit][test] = dict(branch_correct=int((pred[keep] == truth[keep]).sum()),
                controls_correct=int((pred[~keep] == truth[~keep]).sum()),
                sign_recall_counts={k: int((keep & (truth == k) & (pred == k)).sum()) for k in LABELS},
                corrections={pid: p for pid, p in zip(positions[keep].tolist(), pred[keep].tolist())})
    return out


def main():
    source = ROOT/"diagnostics/observe/results.json"
    report = read(source)
    check(digest(source) == ORIGINAL_SHA and digest(obs.CHECKPOINT) == obs.SHA
          and digest(obs.__file__) == report["probe_sha256"] and obs.PROTOCOL == report["protocol"],
          "Changed v1")
    paths, features, pairs = collect(report)
    arrays = obs.encode(paths, features, "cuda")
    index = {k:i for i, k in enumerate(features)}
    result = dict(code_sha256=digest(__file__), source_sha256=ORIGINAL_SHA,
        geometry_sha256=digest(cp5_y_geometry.__file__), optimizer_steps=0,
        training_eligible=False, approval=False, labels=LABELS, same_folds=True,
        description="Separate out-of-fold fits on later expert trajectories and paired normal descents. "
                    "The grid point is the last 200 ms boundary at or before the first center command. "
                    "The center point is the pre-command frame at the start of center. "
                    "The paired expert control always uses nearest measured relative height. "
                    "Per-position class weighting is preserved, including duplicate nominal controls.",
        same_grid_center=sum(p["center_ms"]==p["correction"]["ms"] for p in pairs["grid"]))
    for key, samples in pairs.items():
        r = summarize(samples, arrays, index, report["folds"])
        print(key, r["rgb_state"]["recall"], r["rgb_state"]["macro_recall"],
              r["correction"], r["expert"], r["changed_labels"], r["control_times_ms"], flush=True)
        for p in samples:
            x = p["correction"]
            if p["original_label"] != p["original_prediction"] or x["label"] != x["rgb_state"]:
                print(p["placement_id"], p["original_label"], p["original_prediction"], x, flush=True)
        result[key] = r
    result["cross_time_fit_then_evaluate"] = cross_time(report, pairs, arrays, index)
    result["cross_time_ablation"] = {mode: cross_time(report, pairs, arrays, index, mode)
                                      for mode in ("state", "rgb", "joints_rgb")}
    write_json(OUT, result)


if __name__ == "__main__":
    main()
