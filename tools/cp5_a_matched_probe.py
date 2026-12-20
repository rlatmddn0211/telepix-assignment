"""Post-hoc sensitivity check with equal phase lengths on the two Y signs.

Run with .venv-act/bin/python -m tools.cp5_a_matched_probe. Fit a separate
diagnostic at each staged boundary. Keep all evaluation rows and the v1 folds.
"""
import numpy as np

from telepix.cp3_raw import CAMS, check, digest, write_json
from telepix.phase2 import cp5_a_observe as probe, cp5_a_confirm as reserve
from telepix.phase2.cp5_confirm import fit, infer, summary
from telepix.phase2.cp5_observe import encode, signed
from telepix.phase2.placements import read

ROOT = probe.ROOT


def select(episodes, families):
    by_id = {r["id"]: r for r in episodes}

    def signature(rid):
        t = by_id[rid]["metrics"]
        return (t["used_coarse"], t["fine_start_ms"] - t["align_start_ms"],
                t["descend_start_ms"] - t["align_start_ms"])

    excluded = [f for f in families if signature(f["minus"]) != signature(f["plus"])]
    rejected = {f[k] for f in excluded for k in ("minus", "plus")}
    return rejected, excluded


def prepare():
    checks = ROOT / "observe/results.json"
    physical = ROOT / "physical.jsonl"
    baseline = read(checks)
    check(baseline["source_sha256"] == digest(physical)
          and baseline["code_sha256"] == digest(probe.__file__)
          and digest(probe.obs.CHECKPOINT) == probe.obs.SHA
          and digest(probe.V1 / "diagnostics/observe/results.json") == probe.confirm.ORIGINAL_SHA,
          "Changed original cohort")
    folds = baseline["inherited_folds"]
    episodes = probe.verify_cohort(physical)
    bank, paths, features, groups = probe.collect(episodes, folds)
    families = groups["complete"]
    rejected, excluded = select(episodes, families)
    check(groups == baseline["coverage"] and len(families) == 109 and len(excluded) == 10
          and all(f["radius_mm"] == 4 for f in excluded), "Unexpected cohort")
    source = reserve.DEST / "inputs.json"
    data = read(source)
    check(data["code"] == digest(reserve.__file__) and data["protocol"] == digest(ROOT / "protocol.json")
          and data["source"] == digest(reserve.reserve.ROOT / "source.json")
          and len({r["placement_id"] for r in data["rows"]}) == len(data["rows"]) == 19,
          "Wrong reserve")
    for row in data["rows"]:
        pid = row["placement_id"]
        folder = reserve.DEST / pid
        check(pid.startswith("reserve_") and pid not in folds and
              all(digest(folder / (k+".npy")) == row["frames"][k] for k in CAMS), "Foreign reserve")
        for stage, item in row["samples"].items():
            paths[pid, stage] = folder
            features[pid, stage, item["ms"]] = item["i"], np.array(item["state"], dtype="f4")
    arrays = encode(paths, features, "cuda")
    info = dict(source_sha256=digest(physical), full_probe_sha256=digest(checks),
                reserve_sha256=digest(source), code_sha256=digest(__file__),
                training_eligible=False, optimizer_steps=0, approval=False,
                selection="All original/normal and center controls. Both signs included only if "
                          "coarse usage and lengths to fine and descent agree. All 109 pairs "
                          "retained at evaluation. Same 5 held-out parent folds. Reserve from "
                          "fixed all-training-set fit. Exploratory, no ACT updates.",
                excluded=excluded, fit_pairs=len(families)-len(excluded), tested_pairs=len(families))
    return bank, arrays, {key:i for i,key in enumerate(features)}, data["rows"], rejected, families, info


def main():
    bank, arrays, index, external, rejected, families, info = prepare()
    results = {}
    for stage, examples in bank.items():
        rows = list(examples.values())
        idx = [index[r["placement_id"], r["id"], r["ms"]] for r in rows]
        test = [(r["placement_id"], r["samples"][stage]) for r in external]
        held = [index[pid, stage, sample["ms"]] for pid, sample in test]
        check(not set(held).intersection(idx), "Reserve leakage")
        eligible = np.array([r["id"] not in rejected for r in rows])
        groups = np.array([r["placement_id"] for r in rows])
        folds = np.array([r["fold"] for r in rows])
        result = dict(fit_rows=int(eligible.sum()))
        result["fit_ids"] = sorted(r["id"] for r in rows if r["id"] not in rejected
                                   and r["variant"] != "normal")
        for j, axis in enumerate(probe.AXES):
            y = np.array([probe.LABELS.index(r[axis]) for r in rows])
            pred = np.full(len(rows), -1, dtype=int)
            for fold in [*range(probe.obs.N), None]:
                use = eligible if fold is None else eligible & (folds != fold)
                if fold is not None:
                    check(not set(groups[use]).intersection(groups[folds == fold]), "Parent leakage")
                model = fit([x[idx][use] for x in arrays], groups[use], y[use], 3)
                query = held if fold is None else np.asarray(idx)[folds == fold]
                output = infer(model, [x[query] for x in arrays])
                if fold is not None:
                    pred[folds == fold] = output
            labels = [dict(placement_id=pid, source="policy", label=signed(item["xy_mm"][j]),
                           predicted=probe.LABELS[p]) for (pid,item),p in zip(test,output,strict=True)]
            result[axis] = dict(reserve=dict(summary(labels, probe.LABELS),
                                correct=sum(r["label"] == r["predicted"] for r in labels)))
            for name, roles in (("original", ("original",)), ("original_with_controls", probe.CONTROLS),
                                ("synthetic", ("minus","center","plus"))):
                mask = np.array([r["variant"] in roles for r in rows])
                result[axis][name] = probe.statistics([r for r,m in zip(rows,mask) if m],axis,pred[mask])
            result[axis]["predictions"] = {r["id"]:probe.LABELS[i]
                                           for r,i in zip(rows,pred,strict=True)}
            if stage == "initial" and axis == "y":
                result[axis]["pairs"] = probe.paired(rows, pred, families)
                result[axis]["excluded_pairs"] = probe.paired(rows, pred, info["excluded"])
            print(stage, axis, result[axis]["original"]["correct"],
                  result[axis]["reserve"]["correct"], result[axis].get("pairs"), flush=True)
        results[stage] = result
    write_json(ROOT / "observe/matched.json", dict(info, stages=results))


if __name__ == "__main__":
    main()

