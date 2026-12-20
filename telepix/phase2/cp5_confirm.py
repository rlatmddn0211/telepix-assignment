"""One external check of the fixed A probes on unused, training-only placements.

The original 40 physical handovers and matched controls are the entire fitting
set. All probe coefficients are fixed before the reserve bank is loaded.
Reserve rows describe signal detection at deployment, without new approvals.
"""
from hashlib import sha256

import numpy as np

from ..cp3_raw import CAMS, check, digest
from . import cp5_observe as obs
from .cp5_sources import ROOT as ORIGINAL, a_signals
from .placements import freeze, read

DECISIONS = ("A_x", "A_y", "A_jaw")
MODES = ("state", "rgb_state")
ORIGINAL_SHA = "ec30361a54b46a6ea54ea4a872c073f9950214f0b5c9190e0ae4f919416078e0"
RESERVE_SHA = "f61e950a8ac3f46ecb648b8959bd82e74d1145ae81212a32d3bd1c4eee8cbe07"
GAP = obs.PROTOCOL["reopen_gap_mm"]


def fit(blocks, groups, y, classes):
    """Same centered, balanced dual ridge as cp5_observe.probe, using every fit row."""
    y = np.asarray(y, dtype=int)
    check(all(len(v) == len(y) for v in blocks) and set(y) == set(range(classes)),
          "Fit rows or classes missing")
    w = obs.weights(groups, y)
    w /= np.bincount(y, weights=w)[y]
    w *= len(w)/w.sum()
    gram = obs.similarities(blocks, np.ones(len(y), dtype=bool))
    dual = np.linalg.solve(gram + 1 + np.diag(obs.PROTOCOL["ridge"]/w), np.eye(classes)[y])
    # Export the equivalent linear map so the external set never enters fitting.
    params = []
    for i, block in enumerate(blocks):
        values = np.asarray(block, dtype=np.float64)
        mu = values.mean(0)
        std = np.maximum(1e-6, values.std(0)) if i == 0 else 1.
        centered = (values-mu)/std
        scale = max(1e-6, np.linalg.norm(centered)/np.sqrt(len(y)))
        coef = ((centered/scale).T @ dual) / len(blocks)
        params.append((mu, std*scale, coef))
    return dual.sum(0), params


def infer(model, blocks):
    bias, params = model
    scores = np.tile(bias, (len(blocks[0]), 1))
    for block, (mu, scale, coef) in zip(blocks, params, strict=True):
        scores += ((block-mu)/scale) @ coef
    check(np.isfinite(scores).all(), "Invalid projection")
    return scores.argmax(axis=1)


def original_models():
    folder = ORIGINAL/"diagnostics/observe"
    report = read(folder/"results.json")
    bank = read(folder/"bank.json")
    check(digest(folder/"results.json") == ORIGINAL_SHA and report["protocol"] == obs.PROTOCOL
          and report["checkpoint_sha256"] == obs.SHA == digest(obs.CHECKPOINT)
          and report["probe_sha256"] == digest(obs.__file__)
          and report["bank_sha256"] == digest(folder/"bank.json")
          and bank["sha256"] == digest(folder/"features.npz")
          and report["physical_sha256"] == digest(ORIGINAL/"physical.jsonl"), "Stale original cohort")
    parents = {r["placement_id"] for r in report["branches"].values()
               if r["role"] == "recovery" and "A_x" in r["required"]}
    check(len(parents) == 40 and all(p.startswith("train_") for p in parents), "Wrong fit cohort")
    with np.load(folder/"features.npz") as f:
        features = [f[key] for key in ("state", *CAMS)]
    indices = {tuple(key): i for i, key in enumerate(bank["keys"])}
    models, audit = {}, {}
    for task in DECISIONS:
        # Recover only the original verified labels and frame keys, never the
        # earlier cross-validation predictions or the diagnostic screening rows.
        rows = report["decisions"][task]["rgb_state"]["predictions"]
        classes = obs.LABELS[task]
        pid = [r["placement_id"] for r in rows]
        check(set(pid) == parents and sum(r["source"] == "policy" for r in rows) == 40,
              "Physical and probe cohorts disagree")
        ids = [indices[r["placement_id"], r["source"], r["ms"]] for r in rows]
        y = [classes.index(r["label"]) for r in rows]
        blocks = [x[ids] for x in features]
        audit[task] = dict(rows=len(rows), parents=len(parents), coefficient_sha256={})
        for key, inputs in zip(MODES, (blocks[:1], blocks), strict=True):
            model = fit(inputs, pid, y, len(classes))
            models[task, key] = model
            signature = sha256(model[0].tobytes())
            for values in model[1]:
                for a in values:
                    signature.update(np.asarray(a).tobytes())
            audit[task]["coefficient_sha256"][key] = signature.hexdigest()
    return models, audit


def first_sustained(row):
    if row["kind"] != "A":
        return None
    return min((w for w in row["windows"] if w["eligible"] and w["role"] == "recovery"
                and {"early", "clearance"}.intersection(w["signals"])),
               key=lambda w: w["ms"], default=None)


def reserve_inputs():
    from . import cp5_reserve as reserve
    root = reserve.ROOT
    rows = reserve.read_candidates()
    protocol = read(root/"protocol.json")
    check(digest(root/"protocol.json") == RESERVE_SHA and protocol["probe_sha256"] == ORIGINAL_SHA and protocol["observer_sha256"] == digest(obs.__file__)
          and protocol["gap_mm"] == GAP and protocol["decisions"] == list(DECISIONS)
          and protocol["training_only"] and not protocol["policy_training"]
          and protocol["checkpoint"] == obs.SHA, "Reserve protocol changed")
    bank = {r["placement_id"]: r for r in protocol["placements"]}
    check(len(bank) == len(rows) == 25 and {r["placement_id"] for r in rows} == set(bank)
          and all(v["split"] == "reserve" for v in bank.values()), "Unexpected reserve cohort")
    samples, selected, paths, features = [], {}, {}, {}
    for row in rows:
        window = first_sustained(row)
        if not window:
            continue
        ms, pid = window["ms"], row["placement_id"]
        traces = {}
        for src, folder in (("policy", reserve.PARENTS/"raw"/row["parent_id"]),
                            ("expert", reserve.NORMALS/"raw"/pid)):
            meta = read(folder/"trial.json")
            check(all(meta[k] == v for k, v in bank[pid].items()) and meta["kind"] == src
                  and (meta["success"] if src == "expert" else meta["policy"]["checkpoint"] == obs.SHA),
                  "Mismatched pair")
            paths[pid, src] = folder
            with np.load(folder/"trace.npz") as f:
                traces[src] = {k: f[k] for k in ("state", "ms", "phase", "rgb_ms", "telemetry", "query_ms")}
        actor = traces["policy"]
        signals = a_signals(actor["telemetry"], actor["query_ms"])
        check(ms == min(t for times in signals.values() for t in times)
              and window["gap_mm"] == actor["telemetry"][ms-1, 1], "Changed handover")
        selected[pid] = dict(ms=ms, group=row["group"], gap_mm=window["gap_mm"],
                             correction_xy_mm=[-window["dx_mm"], -window["dy_mm"]])
        for task, src, stamp, label in obs.matched_controls("A", actor, traces["expert"], ms):
            key = (pid, src, stamp)
            image, = np.flatnonzero(traces[src]["rgb_ms"] == stamp)
            state, = np.flatnonzero(traces[src]["ms"] == stamp)
            features[key] = (int(image), traces[src]["state"][state].astype("f4"))
            samples.append((task, key, label))
    return root, samples, selected, paths, features

def summary(rows, classes):
    """Location-class weighted control comparison and raw policy-only counts."""
    groups = [r["placement_id"] for r in rows]
    labels = [classes.index(r["label"]) for r in rows]
    predicted = [classes.index(r["predicted"]) for r in rows]
    confusion = np.zeros((len(classes),)*2)
    if rows:
        np.add.at(confusion, (labels, predicted), obs.weights(groups, labels))
    counts = {c: len({r["placement_id"] for r in rows if r["label"] == c}) for c in classes}
    recall = {c: float(confusion[i, i]/counts[c]) if counts[c] else None for i, c in enumerate(classes)}
    available = all(counts.values())
    macro = float(np.mean(list(recall.values()))) if available else None
    minimum = min(recall.values()) if available else None
    policy = [r for r in rows if r["source"] == "policy"]
    by_class = {c: dict(n=sum(r["label"] == c for r in policy),
                        correct=sum(r["label"] == r["predicted"] == c for r in policy))
                for c in classes}
    return dict(positions=len(set(groups)), rows=len(rows), classes=classes, class_parents=counts,
                confusion=confusion.tolist(), recall=recall, macro_recall=macro, min_recall=minimum,
                parent_only=by_class, errors=[r for r in rows if r["label"] != r["predicted"]],
                meets_recall_thresholds=(macro >= obs.PROTOCOL["min_macro"]
                                         and minimum >= obs.PROTOCOL["min_class"]) if available else None)


def score(models, samples, features, arrays):
    ids = {k: i for i, k in enumerate(features)}
    predictions = []
    for task in DECISIONS:
        rows = [(key, label) for name, key, label in samples if name == task]
        keys = [ids[key] for key, _ in rows]
        for mode in MODES:
            blocks = [x[keys] for x in (arrays[:1] if mode == "state" else arrays)]
            output = infer(models[task, mode], blocks) if rows else []
            for ((pid, src, ms), y), i in zip(rows, output, strict=True):
                predictions.append(dict(placement_id=pid, source=src, ms=ms, decision=task,
                                        mode=mode, label=y, predicted=obs.LABELS[task][i]))
    return predictions


def by_gap(predictions, selected):
    # Bin by the policy's handover gap. Keep all its paired expert controls together.
    result = {}
    for bucket in ("all", "<=84.5", ">84.5"):
        pids = [pid for pid, x in selected.items()
                if bucket == "all" or (x["gap_mm"] <= GAP) == (bucket == "<=84.5")]
        decisions, overlap = {}, {}
        subset = [r for r in predictions if r["placement_id"] in pids]
        for task in DECISIONS:
            decisions[task] = {m: summary([r for r in subset if r["mode"] == m and r["decision"] == task],
                                          obs.LABELS[task]) for m in MODES}
        for mode in MODES:
            errors = {}
            for pid in pids:
                policy = [r for r in subset if r["placement_id"] == pid and
                          r["mode"] == mode and r["source"] == "policy"]
                check(len(policy) == 3 and {r["decision"] for r in policy} == set(DECISIONS),
                      "Expected one handover per position and decision")
                missed = [r["decision"] for r in policy if r["label"] != r["predicted"]]
                if missed:
                    errors[pid] = missed
            overlap[mode] = dict(all_correct=len(pids)-len(errors), misses=errors,
                                 both_axes_wrong=sum({"A_x", "A_y"} <= set(x) for x in errors.values()))
        result[bucket] = dict(positions=len(pids), decisions=decisions, overlap=overlap)
    return result


def main():
    models, audit = original_models()
    root, samples, selected, paths, features = reserve_inputs()
    arrays = obs.encode(paths, features, "cuda") if features else ()
    predictions = score(models, samples, features, arrays)
    bins = by_gap(predictions, selected)
    report = dict(protocol_sha256=RESERVE_SHA, source_sha256=digest(root/"source.json"),
                  code_sha256=digest(__file__), original_sha256=ORIGINAL_SHA,
                  checkpoint_sha256=obs.SHA, optimizer_steps=0, training_eligible=False, approval=False,
                  fit=audit, selected=selected, unique_observations=len(features),
                  reference_thresholds=dict(min_class=obs.PROTOCOL["min_class"],
                                            min_macro=obs.PROTOCOL["min_macro"],
                                            min_parents=obs.PROTOCOL["min_parents"]),
                  bins=bins, predictions=predictions)
    freeze(root/"observe/results.json", report)
    for k, v in bins.items():
        print(k, v["positions"], "total", v["overlap"]["rgb_state"])
        for task, data in v["decisions"].items():
            d = data["rgb_state"]
            print(task, d["macro_recall"], d["recall"], d["parent_only"])


if __name__ == "__main__":
    main()

