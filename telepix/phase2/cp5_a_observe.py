"""Cross-fit ACT input probes at Recovery A's horizontal alignment boundaries.

Use the fixed CP5 v1 folds, grouping every variant and its normal control by
the original training location. Only the ridge probe is fitted. The stages
select evaluation frames and are never provided as model inputs.
"""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..cp3_raw import CAMS, check, digest, write_json
from . import cp5_a_collect as collector, cp5_confirm as confirm, cp5_observe as obs
from .cp5_branches import records
from .cp5_sources import ROOT as V1, NORMALS
from .placements import read
from .recorder import load

ROOT = collector.ROOT
STAGES = ("initial", "fine")
AXES = ("x", "y")
LABELS = obs.LABELS["A_y"]
CONTROLS = ("original", "normal")


def validate(row, originals, folds):
    pid = row["placement_id"]
    source = originals.get(pid)
    check(source is not None and pid.startswith("train_") and row["fold"] == folds[pid]
          and row["replay_passed"] and row["kind"] == "A" and
          all(row[k] == source[k] for k in ("parent_id", "parent_sha256", "branch_ms")),
          "Unverified v2 branch, foreign parent or split leakage")
    v, radius = row["variant"], row["radius_mm"]
    check((v in ("original", "center") and radius == 0) or
          (v in ("minus", "plus") and radius > obs.PROTOCOL["signed_deadband_mm"]),
          "Invalid synthetic role or radius")
    check(source["xy_um"][0] == row["xy_um"][0] and max(map(abs, row["xy_um"])) <= 10000
          and (v != "original" or source["xy_um"] == row["xy_um"]), "Moved parent or changed X")


def boundary(trace, stage):
    """Return the observation immediately before the first stage command."""
    labels = ("coarse", "fine") if stage == "initial" else ("fine",)
    i = int(np.flatnonzero(np.isin(trace["phase"], labels))[0])
    ms = int(trace["ms"][i])
    check(i > 0 and i % 4 == 0 and ms in trace["query_ms"] and
          ms == trace["ms"][0] + i*50, "Wrong ACT query boundary")
    return i


def observation(trace, i, row, stage):
    ms = int(trace["ms"][i])
    j, = np.flatnonzero(trace["rgb_ms"] == ms)
    t = trace["telemetry"][ms - int(trace["ms"][0]) - 1]
    check(t[0] == ms and t[15] > 0 and not t[16], "Not a supported precontact observation")
    state = trace["state"][i].astype("f4")
    xy = (t[12:14] - t[9:11]).tolist()
    value = {k: row[k] for k in ("placement_id", "id", "variant", "radius_mm", "fold")}
    value.update(stage=stage, phase=str(trace["phase"][i]), ms=ms, xy_mm=xy,
                 height_mm=float(t[11]-t[14]), x=obs.signed(xy[0]), y=obs.signed(xy[1]))
    return value, (int(j), state)


def group_variants(rows):
    """A single shared centre per parent. Exclude partial families from both fits."""
    seen, centers, originals = {}, {}, {}
    families = defaultdict(dict)
    for r in rows:
        pid, role, radius = r["placement_id"], r["variant"], r["radius_mm"]
        key = pid, role, radius
        check(key not in seen, "Duplicate variant")
        seen[key] = r["id"]
        if role == "original":
            originals[pid] = r["id"]
        elif role == "center":
            centers[pid] = r["id"]
        else:
            families[pid, radius][role] = r["id"]
    keep, complete, incomplete = set(originals.values()), [], []
    for (pid, radius), pair in sorted(families.items()):
        required = {"original": originals.get(pid), "center": centers.get(pid),
                    "minus": pair.get("minus"), "plus": pair.get("plus")}
        info = dict(placement_id=pid, radius_mm=radius, **required)
        if all(required.values()):
            keep.update(required.values())
            complete.append(info)
        else:
            incomplete.append(info)
    return keep, complete, incomplete


def check_triplet(family, rows, inputs):
    """Only before initial alignment do the three variants share an identical pose."""
    center = inputs[family["center"]]
    for role, sign in (("minus", -1), ("center", 0), ("plus", 1)):
        rid = family[role]
        sample = rows[rid]
        check(sample["y"] == (role if sign else "nominal")
              and abs(sample["xy_mm"][1] - sign*family["radius_mm"]) < .001
              and sample["ms"] == rows[family["center"]]["ms"]
              and abs(sample["xy_mm"][0] - rows[family["center"]]["xy_mm"][0]) < .001,
              "Incorrect matched placement or query")
        check(all(np.array_equal(a, b) for a, b in zip(inputs[rid], center, strict=True)),
              "Sibling state or previous action differs")


def verified_traces(rows, sources):
    """Stream verified episodes in manifest order, overlapping large RGB checksums."""
    def fetch(row):
        pid = row["placement_id"]
        normal = NORMALS / "raw" / pid
        folder = ROOT / "branches" / row["id"]
        check(digest(folder / "audit.json") == row["source"], "Stale branch")
        control = None
        if row["variant"] == "original":
            check(digest(normal / "audit.json") == sources[pid]["expert_sha256"], "Foreign control")
            control = load(normal)
        return row, folder, load(folder), normal, control

    with ThreadPoolExecutor(4) as pool:
        yield from pool.map(fetch, rows)


def collect(rows, folds):
    originals = {r["placement_id"]: r for r in records(V1 / "physical.jsonl")
                 if r["kind"] == "A" and r["role"] == "recovery"}
    check(len(originals) == 40 and len({r["id"] for r in rows}) == len(rows), "Invalid cohort")
    for row in rows:
        validate(row, originals, folds)
    keep, families, partial = group_variants(rows)
    sources = read(V1 / "source.json")["placements"]
    paths, features, inputs, bank = {}, {}, {}, {k: {} for k in STAGES}

    def add(folder, trace, row, stage, i):
        sample, observation_input = observation(trace, i, row, stage)
        pid, rid = sample["placement_id"], sample["id"]
        key = pid, rid, sample["ms"]
        paths[pid, rid] = folder
        features[key] = observation_input
        check(rid not in bank[stage], "Duplicate observation")
        bank[stage][rid] = sample
        if stage == "initial":
            inputs[rid] = (observation_input[1], trace["velocity"][i], trace["prev_target"][i])
        return sample

    selected = [r for r in rows if r["id"] in keep]
    for row, folder, (meta, trace), normal, reference in verified_traces(selected, sources):
        rid, pid = row["id"], row["placement_id"]
        original = row["variant"] == "original"
        check(meta["success"] and meta["strict_ms"] >= 1000 and not trace["limited"].any()
              and meta["split"] == ("train" if original else "dev")
              and meta["kind"] == "cp5_a_v2" and meta["branch_kind"] == "A"
              and meta["checkpoint"] == obs.SHA and not meta["training_eligible"]
              and all(meta[k] == row[k] for k in ("placement_id", "xy_um", "id", "parent_id",
                      "parent_sha256", "branch_ms", "fold", "variant", "radius_mm", "split")),
              "Wrong branch metadata")
        for stage in STAGES:
            add(folder, trace, row, stage, boundary(trace, stage))
        if not original:
            continue
        expert, control = reference
        check(expert["success"] and expert["split"] == "train" and expert["xy_um"] == row["xy_um"]
              and expert["kind"] == "expert" and expert["id"] == pid, "Wrong control")
        desc = np.flatnonzero(control["phase"] == "descend")
        z = control["telemetry"][control["ms"][desc]-1]
        for stage in STAGES:
            target = bank[stage][rid]["height_mm"]
            i = desc[np.argmin(abs(z[:, 11]-z[:, 14]-target))]
            ref = add(normal, control, dict(row, id="normal_"+pid, variant="normal"), stage, i)
            check(ref["x"] == ref["y"] == "nominal", "Matched control not centered")
    for family in families:
        check_triplet(family, bank["initial"], inputs)
    coverage = dict(eligible_originals=len(originals), complete=families, incomplete=partial,
                    excluded=sorted({r["id"] for r in rows} - keep))
    return bank, paths, features, coverage


def crossfit(rows, inputs, folds, augmented):
    """No held-out sibling enters the fit, including its matched normal control."""
    groups = np.asarray([r["placement_id"] for r in rows])
    assignment = np.asarray([folds[pid] for pid in groups])
    check(len(rows) and all(r["fold"] == f for r, f in zip(rows, assignment, strict=True))
          and set(assignment) == set(range(obs.N)), "Changed parent fold or incomplete bank")
    eligible = np.array([augmented or r["variant"] in CONTROLS for r in rows])
    output = {name: {axis: np.full(len(rows), -1, int) for axis in AXES} for name in confirm.MODES}
    for f in range(obs.N):
        train, test = (assignment != f) & eligible, assignment == f
        check(not set(groups[train]).intersection(groups[test]), "Held-out sibling entered training")
        for name, blocks in zip(confirm.MODES, (inputs[:1], inputs), strict=True):
            fit = [a[train] for a in blocks]
            heldout = [a[test] for a in blocks]
            for axis in AXES:
                y = np.array([LABELS.index(r[axis]) for r in rows])
                model = confirm.fit(fit, groups[train], y[train], len(LABELS))
                output[name][axis][test] = confirm.infer(model, heldout)
    return output


def statistics(rows, axis, predicted):
    check(len(rows) == len(predicted) and np.isin(predicted, np.arange(len(LABELS))).all(),
          "Missing predictions")
    labeled = [dict(placement_id=r["placement_id"], label=r[axis], predicted=LABELS[p],
                    source="policy" if r["variant"] == "original" else r["variant"])
               for r, p in zip(rows, predicted, strict=True)]
    summary = confirm.summary(labeled, LABELS)
    del summary["errors"]
    summary["correct"] = sum(r["label"] == r["predicted"] for r in labeled)
    summary["folds_per_class"] = {c: len({r["fold"] for r in rows if r[axis] == c}) for c in LABELS}
    return summary


def paired(rows, pred, families):
    """Report joint signs and nominal control on held-out *initial* triplets."""
    output = {}
    phases = {r["id"]: r["phase"] for r in rows}
    guesses = {r["id"]: LABELS[p] for r, p in zip(rows, pred, strict=True)}
    for f in families:
        key = f"{f['radius_mm']:g}"
        phases_in_pair = {phases[f[role]] for role in ("minus", "plus")}
        group = phases_in_pair.pop() if len(phases_in_pair) == 1 else "mixed"
        item = output.setdefault(key, dict(n=0, both=0, center=0, all_three=0,
                                           by_phase={}))
        both = guesses[f["minus"]] == "minus" and guesses[f["plus"]] == "plus"
        center = guesses[f["center"]] == "nominal"
        detail = item["by_phase"].setdefault(group, dict(n=0, both=0, center=0, all_three=0))
        for block in (item, detail):
            block["n"] += 1
            block["both"] += int(both)
            block["center"] += int(center)
            block["all_three"] += int(both and center)
    return output


def evaluate(bank, index, arrays, folds, families):
    results = {}
    for stage, examples in bank.items():
        rows = list(examples.values())
        ids = [index[r["placement_id"], r["id"], r["ms"]] for r in rows]
        blocks = tuple(x[ids] for x in arrays)
        subsets = {"original_with_controls": [r["variant"] in CONTROLS for r in rows],
                   "original": [r["variant"] == "original" for r in rows],
                   "synthetic": [r["variant"] not in CONTROLS for r in rows]}
        if stage == "initial":
            for phase in ("coarse", "fine"):
                subsets[phase] = [r["phase"] == phase and r["variant"] == "original" for r in rows]
        report = dict(observations=rows)
        for augmented in (False, True):
            name = "augmented" if augmented else "unaugmented"
            by_mode = crossfit(rows, blocks, folds, augmented)
            report[name] = {}
            for mode, guesses in by_mode.items():
                result = {}
                for axis, pred in guesses.items():
                    for i, row in enumerate(rows):
                        row[f"{name}_{mode}_{axis}"] = LABELS[pred[i]]
                    result[axis] = {key: statistics([r for r, use in zip(rows, mask) if use], axis, pred[mask])
                                    for key, mask in subsets.items() if any(mask)}
                    if axis == "y" and stage == "initial":
                        result[axis]["pairs"] = paired(rows, pred, families)
                report[name][mode] = result
        results[stage] = report
    return results


def verify_cohort(physical):
    check(read(ROOT / "protocol.json") == collector.protocol(), "Stale staged protocol")
    design = {r["id"]: r for r in records(ROOT / "design.jsonl")}
    attempts = records(ROOT / "attempts.jsonl")
    check(len(design) == len(attempts) and set(design) == {r["id"] for r in attempts},
          "Incomplete design or attempts")
    for r in attempts:
        check(all(r[k] == v for k, v in design[r["id"]].items() if k != "reference"),
              "Design mismatch")
    rows = records(physical)
    check(rows == [r for r in attempts if r["success"] and r["replay_passed"]],
          "Selection changed after revision")
    return rows


def main():
    original = V1 / "diagnostics/observe/results.json"
    v1 = read(original)
    check(digest(original) == confirm.ORIGINAL_SHA and v1["protocol"] == obs.PROTOCOL
          and digest(obs.CHECKPOINT) == obs.SHA and digest(obs.__file__) == v1["probe_sha256"]
          and digest(V1 / "physical.jsonl") == v1["physical_sha256"], "Stale CP5 v1")
    physical = ROOT / "physical.jsonl"
    source = digest(physical)
    folds = v1["folds"]
    bank, paths, features, coverage = collect(verify_cohort(physical), folds)
    print("Encoding", len(features), "observations", flush=True)
    arrays = obs.encode(paths, features, "cuda")
    index = {key: i for i, key in enumerate(features)}
    stages = evaluate(bank, index, arrays, folds, coverage["complete"])
    check(digest(physical) == source, "Cohort changed during scoring")
    report = dict(code_sha256=digest(__file__), source_sha256=source,
                  attempts_sha256=digest(ROOT / "attempts.jsonl"), design_sha256=digest(ROOT / "design.jsonl"),
                  collection_sha256=digest(ROOT / "protocol.json"),
                  confirm_sha256=digest(confirm.__file__), original_sha256=confirm.ORIGINAL_SHA,
                  checkpoint_sha256=obs.SHA, optimizer_steps=0, training_eligible=False, approval=False,
                  protocol=obs.PROTOCOL, inherited_folds=folds, coverage=coverage, stages=stages,
                  interpretation="All stages use group-held-out predictions on train locations only. "
                  "Unaugmented fits use original and normal. Augmented fits add complete synthetic "
                  "families. Initial means first coarse or fine. Fine includes pre-command frames "
                  "after coarse motion. Pair metrics apply only to initial observations.")
    output = ROOT / "observe/results.json"
    write_json(output, report)
    compact = {k: {name: stage[name]["rgb_state"] for name in ("unaugmented", "augmented")}
               for k, stage in stages.items()}
    write_json(output.with_name("summary.json"), dict(results_sha256=digest(output),
               approval=False, optimizer_steps=0, interpretation=report["interpretation"],
               complete_pairs=len(coverage["complete"]), excluded=len(coverage["excluded"]),
               rgb_state=compact))
    for key, stage in stages.items():
        for name in ("unaugmented", "augmented"):
            for mode, axes in stage[name].items():
                for axis, data in axes.items():
                    metrics = data["original_with_controls"]
                    print(key, name, mode, axis, data["original"]["correct"], metrics["macro_recall"],
                          metrics["recall"], data.get("pairs", {}), flush=True)


if __name__ == "__main__":
    main()

