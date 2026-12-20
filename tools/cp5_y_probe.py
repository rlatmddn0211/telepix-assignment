"""CP5 Y-only diagnostics on the frozen v1 handovers and matched controls.

Run from repo root with .venv-act/bin/python -m tools.cp5_y_probe.
Only writes the supplemental report. No CP5 gates or ACT coefficients are changed.
"""
from pathlib import Path
from unittest.mock import patch

import numpy as np

from telepix.cp3_raw import CAMS, check, digest, write_json
from telepix.phase2 import cp5_confirm as confirm, cp5_observe as obs
from telepix.phase2.cp5_sources import ROOT
from telepix.phase2.placements import read


OUT = Path("results/phase2/cp5/y_axis/probe.json")
LABELS = obs.LABELS["A_y"]
SEEDS = range(20261220, 20261270)
MODES = {
    "rgb_state": ("state", *CAMS),
    "state": ("state",),
    "rgb": CAMS,
    "wrist": ("wrist",),
    "external": ("external",),
    "state_wrist": ("state", "wrist"),
    "state_external": ("state", "external"),
    "joints": ("joints",),
    "gap": ("gap",),
    "joints_rgb": ("joints", *CAMS),
    "gap_rgb": ("gap", *CAMS),
}


def inputs():
    folder = ROOT / "diagnostics/observe"
    report, bank = read(folder / "results.json"), read(folder / "bank.json")
    check(digest(folder / "results.json") == confirm.ORIGINAL_SHA
          and report["bank_sha256"] == digest(folder / "bank.json")
          and bank["sha256"] == digest(folder / "features.npz")
          and report["physical_sha256"] == digest(ROOT / "physical.jsonl")
          and report["protocol"] == obs.PROTOCOL
          and report["probe_sha256"] == digest(obs.__file__)
          and report["checkpoint_sha256"] == obs.SHA == digest(obs.CHECKPOINT),
          "Not the frozen CP5 original")
    ids = {tuple(key): i for i, key in enumerate(bank["keys"])}
    rows = [(r["placement_id"], r["source"], r["ms"], r["label"])
            for r in report["decisions"]["A_y"]["rgb_state"]["predictions"]]
    with np.load(folder / "features.npz") as cache:
        ix = [ids[key[:3]] for key in rows]
        orig = [cache[k][ix].astype(float) for k in ("state", *CAMS)]
    n = len(rows)
    root, samples, _, paths, features = confirm.reserve_inputs()
    external = read(root / "observe/results.json")
    check(not external["approval"] and external["original_sha256"] == confirm.ORIGINAL_SHA
          and external["source_sha256"] == digest(root / "source.json")
          and external["protocol_sha256"] == confirm.RESERVE_SHA, "Changed external cohort")
    extra = obs.encode(paths, features, "cuda")
    ids = {key: i for i, key in enumerate(features)}
    rows += [(*key, label) for task, key, label in samples if task == "A_y"]
    ix = [ids[key[:3]] for key in rows[n:]]
    arrays = [np.vstack((a, b[ix])) for a, b in zip(orig, extra, strict=True)]
    check(n == 80 and len(rows) == 118 and len(set(row[0] for row in rows)) == 59,
          "Expected one ACT and one expert per position")
    return report, external, rows, arrays, n, digest(root / "observe/results.json")


def split(report, seed):
    # Reuse the v1 label-only stratification on all original cohorts. The
    # in-memory seed is restored immediately. No prediction enters stratification.
    cohorts = [[(name, (r["placement_id"], r["source"], r["ms"]), r["label"])
                for name, d in report[key].items() for r in d["rgb_state"]["predictions"]]
               for key in ("decisions", "screen_only")]
    with patch.dict(obs.PROTOCOL, seed=seed):
        return obs.split_groups(report["folds"], cohorts)


def kernels(arrays):
    # Train-only centering of XX^T matches centering each high-dimensional
    # camera independently. The camera-only experiments must NOT treat the
    # first retained camera as tabular features and z-score each pixel/channel.
    state, *cams = arrays
    return state, {k: x @ x.T for k, x in zip(CAMS, cams, strict=True)}


def normalized(inputs, train):
    state, grams = inputs
    tab = (state - state[train].mean(0)) / np.maximum(1e-6, state[train].std(0))
    joints = tab[:, :6] @ tab[:, :6].T
    gap = tab[:, 6:] @ tab[:, 6:].T

    def scale(g):
        return max(np.diag(g)[train].mean(), 1e-12)

    s = scale(joints + gap)
    result = {"state": (joints+gap)/s, "joints": joints/scale(joints), "gap": gap/scale(gap),
              "state_joints": joints/s, "state_gap": gap/s}
    for key, g in grams.items():
        avg = g[:, train].mean(axis=1)
        centered = g - avg[:, None] - avg[None, :] + avg[train].mean()
        result[key] = centered/scale(centered)
    return result


def predict(rows, features, splits, modes=MODES):
    positions = np.array([r[0] for r in rows])
    y = np.array([LABELS.index(r[3]) for r in rows])
    w = obs.weights(positions, y)
    scores = {k: np.full((len(y), 3), np.nan) for k in modes}
    parts = {k: np.full((len(y), 3), np.nan)
             for k in ("intercept", "state_joints", "state_gap", *CAMS)}
    for train, test in splits:
        check(not set(positions[train]).intersection(positions[test]), "Placement leak")
        grams = normalized(features, train)
        W = w[train] / np.bincount(y[train], weights=w[train])[y[train]]
        W *= len(W)/W.sum()
        target = np.eye(3)[y[train]]
        for name in modes:
            blocks = MODES[name]
            K = sum(grams[k] for k in blocks)/len(blocks)
            dual = np.linalg.solve(K[train][:, train] + 1 + np.diag(obs.PROTOCOL["ridge"]/W),
                                   target)
            scores[name][test] = (K[test][:, train]+1) @ dual
            if name == "rgb_state":
                for key in parts:
                    parts[key][test] = (dual.sum(0) if key == "intercept" else
                                        grams[key][test][:, train] @ dual / len(blocks))
                np.testing.assert_allclose(sum(parts.values())[test], scores[name][test], atol=1e-10)
    return scores, parts


def predictions(rows, scores):
    check(np.isfinite(scores).all(), "Missing prediction")
    return [dict(placement_id=pid, source=src, ms=ms, label=label, predicted=LABELS[int(p)])
            for (pid, src, ms, label), p in zip(rows, scores.argmax(1), strict=True)]


def metrics(rows, scores):
    pred = predictions(rows, scores)
    stats = confirm.summary(pred, LABELS)
    stats.pop("meets_recall_thresholds")
    sign = []
    for r, v in zip(pred, scores, strict=True):
        if r["label"] != "nominal":
            sign.append(dict(r, predicted="plus" if v[2] > v[0] else "minus" if v[2] < v[0] else "tie"))
    stats["ignoring_nominal"] = {k: dict(n=sum(r["label"] == k for r in sign),
        correct=sum(r["label"] == r["predicted"] == k for r in sign)) for k in ("minus", "plus")}
    return stats


def details(rows, scores, parts):
    out = []
    for i, (pid, src, ms, y) in enumerate(rows):
        v = scores["rgb_state"][i]
        label = LABELS.index(y)
        ref = 1 if label != 1 else (2 if v[2] > v[0] else 0)
        margin = {k: float(p[i, label] - p[i, ref]) for k, p in parts.items()}
        check(abs(sum(margin.values()) - (v[label]-v[ref])) < 1e-9, "Decomposition error")
        out.append(dict(placement_id=pid, source=src, ms=ms, label=y,
                        scores=dict(zip(LABELS, v.tolist())), reference=LABELS[ref],
                        margin=float(v[label]-v[ref]), contributions=margin,
                        predicted={k: LABELS[int(s[i].argmax())] for k, s in scores.items()}))
    return out


def oof_splits(rows, fold):
    loc = np.array([fold[r[0]] for r in rows])
    return [(loc != f, loc == f) for f in range(obs.N)]


def repeat(rows, inputs, report):
    all_stats = []
    correct = np.zeros(len(rows), dtype=int)
    for seed in SEEDS:
        folds = split(report, seed)
        scores, _ = predict(rows, inputs, oof_splits(rows, folds), modes=("rgb_state",))
        stats = metrics(rows, scores["rgb_state"])
        correct += [r["label"] == r["predicted"] for r in predictions(rows, scores["rgb_state"])]
        all_stats.append(dict(seed=seed, recall=stats["recall"], macro_recall=stats["macro_recall"],
                              min_recall=stats["min_recall"]))
    return dict(runs=all_stats, n=len(SEEDS),
                per_case=[dict(placement_id=r[0], source=r[1], label=r[3], correct=int(n))
                          for r, n in zip(rows, correct, strict=True)],
                counts_above_recall_floors=sum(s["macro_recall"] >= obs.PROTOCOL["min_macro"]
                    and s["min_recall"] >= obs.PROTOCOL["min_class"] for s in all_stats))


def main():
    report, reserve, rows, arrays, n, external_sha = inputs()
    train = np.arange(len(rows)) < n
    check(split(report, obs.PROTOCOL["seed"]) == report["folds"], "Split mismatch")
    original = rows[:n]
    features = kernels([x[:n] for x in arrays])
    oof, oof_parts = predict(original, features, oof_splits(original, report["folds"]))
    held, held_parts = predict(rows, kernels(arrays), [(train, ~train)])
    out = dict(version=1, original_sha256=confirm.ORIGINAL_SHA, reserve_sha256=external_sha,
               code_sha256=digest(__file__), checkpoint_sha256=obs.SHA, updates=0, approval=False,
               interpretation="Exploratory diagnostics only. True minus nominal score contributions "
               "are additive centered linear terms, not probabilities. For nominal rows the "
               "reference is the stronger direction. Ignoring nominal keeps the fitted three-way "
               "probe and compares only the two direction scores on non-nominal observations.",
               classes=LABELS, modes=MODES)
    for key, ix, scores, parts in (("original", train, oof, oof_parts),
                                   ("reserve", ~train, held, held_parts)):
        r = original if key == "original" else rows[n:]
        if key == "reserve":
            scores = {k: v[ix] for k, v in scores.items()}
            parts = {k: v[ix] for k, v in parts.items()}
        for mode in ("state", "rgb_state"):
            expected = (report["decisions"]["A_y"][mode]["predictions"] if key == "original"
                        else [v for v in reserve["predictions"] if v["decision"] == "A_y"
                              and v["mode"] == mode])
            observed = predictions(r, scores[mode])
            check([{k: z[k] for k in observed[0]} for z in expected] == observed,
                  f"{key} v1 prediction mismatch in {mode}")
        summary = {m: metrics(r, v) for m, v in scores.items()}
        out[key] = dict(metrics=summary, rows=details(r, scores, parts))
        for m, v in summary.items():
            print(key, m, round(v["macro_recall"], 3), v["recall"], v["ignoring_nominal"], flush=True)
        for x in out[key]["rows"]:
            if x["source"] == "policy" and x["predicted"]["rgb_state"] != x["label"]:
                print(x["placement_id"], x["label"], x["scores"], x["contributions"], flush=True)
    out["sensitivity"] = repeat(original, features, report)
    print("Split sensitivity", out["sensitivity"]["counts_above_recall_floors"], "of", len(SEEDS))
    write_json(OUT, out)


if __name__ == "__main__":
    main()
