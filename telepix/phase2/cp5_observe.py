"""Diagnostic only. Probe single-frame ACT inputs, leaving the 200K policy frozen.

Prepare candidate and control features with .venv-act and --prepare. A second
invocation reads physical.jsonl and scores the first verified branch per parent.
No probe consumes an ACT action, timestamp, phase, object pose or teacher frame.
The physics log is used only for making labels and choosing matched controls.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from ..cp3_raw import CAMS, check, digest, write_json
from .placements import load as train_bank, read

CHECKPOINT = Path("outputs/phase2/cp4/act200k/train50/epoch_234.pt")
SHA = "5eac977ed968fb1be7f531a9d29acf8d2a0e4de1bebe34ec71cde77829a2a850"
LABELS = {"A_x": ["minus", "nominal", "plus"], "A_y": ["minus", "nominal", "plus"],
          "A_jaw": ["keep_open", "reopen", "close"],
          "B": ["stabilize", "lift"], "C": ["wait", "transfer"]}
PROTOCOL = dict(seed=20261219, folds=5, min_parents=10, min_macro=.80, min_class=.70,
                ridge=.1, signed_deadband_mm=.2, reopen_gap_mm=84.5, classes=LABELS,
                vision="frozen ACT ResNet layer4, spatial maps, equal RMS blocks",
                grouping="one placement per fold assignment, label-stratified",
                weighting="equal weight per placement within each class",
                approval="all required decisions pass RGB+state in physical cohort")
N = PROTOCOL["folds"]


def signed(mm):
    if abs(mm) <= PROTOCOL["signed_deadband_mm"]:
        return "nominal"
    return "plus" if mm > 0 else "minus"


def matched_controls(kind, policy, normal, ms):
    """Return a list of (decision, source, time, label) for one handover."""
    t = policy["telemetry"][ms-1]
    t_exp = normal["telemetry"]
    controls = []
    def nominal(stage, measure=None, target=None):
        stamps = normal["ms"][:-1][normal["phase"] == stage]
        index = 0 if measure is None else np.argmin(abs(measure[stamps-1] - target))
        return int(stamps[index])

    if kind == "A":
        h, gap = t[11]-t[14], t[1]
        desc = nominal("descend", t_exp[:, 11]-t_exp[:, 14], h)
        for j, axis in enumerate(("A_x", "A_y")):
            check(signed(t_exp[desc-1, 12+j]-t_exp[desc-1, 9+j]) == "nominal",
                  "Matched normal descent not centered")
            controls.extend([(axis, "policy", ms, signed(t[12+j]-t[9+j])),
                             (axis, "expert", desc, "nominal")])
        jaw = "reopen" if gap <= PROTOCOL["reopen_gap_mm"] else "keep_open"
        controls.extend([("A_jaw", "policy", ms, jaw), ("A_jaw", "expert", desc, "keep_open")])
        # Include both onset and similarly narrow normal closing hands. Deduplicate.
        for close in sorted({nominal("close"), nominal("close", t_exp[:, 1], gap)}):
            controls.append(("A_jaw", "expert", close, "close"))
    elif kind == "B":
        controls = [("B", "policy", ms, "stabilize"),
                    ("B", "expert", nominal("grasp", t_exp[:, 1], t[1]), "stabilize"),
                    ("B", "expert", nominal("lift", t_exp[:, 7], t[7]), "lift")]
    else:
        check(kind == "C", "Unknown decision")
        controls = [("C", "policy", ms, "transfer")]
    return controls


def build_bank(candidates, parents, normals):
    """Join only the train bank, with an exact recorded RGB frame for each input."""
    approved = {r["placement_id"]: r for r in train_bank(normals)}
    check(len(candidates) == len(approved) == 50 and
          {r["placement_id"] for r in candidates} == set(approved), "Foreign placement")
    plan, paths, features, files = {}, {}, {}, {}
    for row in candidates:
        pid = row["placement_id"]
        actor, expert = parents/"raw"/("act_"+pid), normals/"raw"/pid
        traces = {}
        for source, path in (("policy", actor), ("expert", expert)):
            meta = read(path/"trial.json")
            check(all(meta[k] == v for k, v in approved[pid].items())
                  and meta["kind"] == source and meta["success"] == (source == "expert"),
                  "Mismatched train source")
            if source == "policy":
                check(meta["policy"]["checkpoint"] == SHA and
                      digest(path/"audit.json") == row["parent_sha256"], "Foreign policy or parent")
            files[path.name] = digest(path/"audit.json")
            for name, sha in read(path/"audit.json")["files"].items():
                check(digest(path/name) == sha, "Changed raw data")
            with np.load(path/"trace.npz") as trace:
                traces[source] = {k: trace[k] for k in ("state", "ms", "rgb_ms", "phase", "telemetry")}
            paths[pid, source] = path

        def record(samples):
            result = []
            for task, src, ms, label in samples:
                trace = traces[src]
                index, = np.flatnonzero(trace["rgb_ms"] == ms)
                i, = np.flatnonzero(trace["ms"] == ms)
                key = (pid, src, int(ms))
                if key not in features:
                    features[key] = (int(index), trace["state"][i].astype(np.float32))
                result.append((task, key, label))
            return result

        for window in row["windows"]:
            if window["eligible"]:
                ms = window["ms"]
                plan[pid, ms] = record(matched_controls(row["kind"], traces["policy"], traces["expert"], ms))
        # C has just one real stalled parent. Keep the hold/transfer input pairs
        # across the train bank to quantify ambiguity separately from sample count.
        ex = traces["expert"]
        transfer = int(ex["ms"][:-1][ex["phase"] == "transfer"][0])
        wait = transfer - 500
        check(ex["phase"][wait//50] == "hold", "Expected a normal elevated hold")
        plan[pid, "C"] = record([("C", "expert", wait, "wait"),
                                 ("C", "expert", transfer, "transfer")])
        if pid == "train_20_01":
            check(not traces["policy"]["telemetry"][:4500, 16].any(), "Expected empty hand")
            plan[pid, "C"] += record([("C", "policy", 4500, "wait")])
    return plan, paths, features, files


def encode(paths, features, device):
    """Only [0,1] RGB and the seven measured float32 coordinates are encoded."""
    import torch
    from .train import load_policy
    from ..cp4_policy import _stats, STATE
    torch.set_num_threads(1)
    model, info = load_policy(CHECKPOINT, device)
    model.requires_grad_(False)
    mean, scale = _stats(info, STATE)
    x = torch.from_numpy(np.stack([v[1] for v in features.values()]))
    state = ((x-mean)/scale).numpy()
    cameras = []
    with torch.inference_mode():
        for name in CAMS:
            batches = []
            keys = list(features)
            for start in range(0, len(keys), 32):
                frames = [np.load(paths[pid, src]/(name+".npy"), mmap_mode="r")[features[pid, src, ms][0]]
                          for pid, src, ms in keys[start:start+32]]
                x = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)
                check(x.dtype == torch.uint8 and x.shape[1:] == (3, 240, 320), "RGB contract")
                x = x.contiguous().float().div_(255).to(device)
                out = model.model.backbone(x)["feature_map"].flatten(1)
                batches.append(out.cpu().numpy())
            cameras.append(np.concatenate(batches))
    check(not model.training and all(p.grad is None for p in model.parameters()), "Not frozen")
    return state, *cameras


def prepare(root, device):
    from .cp5_sources import read_candidates, PARENTS, NORMALS
    cands = read_candidates(root)
    plan, paths, features, files = build_bank(cands, PARENTS, NORMALS)
    check(digest(CHECKPOINT) == SHA, "Wrong ACT checkpoint")
    folder = root/"diagnostics/observe"
    folder.mkdir(exist_ok=True, parents=True)
    meta, cache = folder/"bank.json", folder/"features.npz"
    key = dict(version=1, checkpoint_sha256=SHA, source_files=files,
               candidates_sha256=digest(root/"candidates.jsonl"), protocol=PROTOCOL,
               keys=[list(k) for k in features])
    if meta.exists():
        saved = read(meta)
        check(saved == dict(key, sha256=digest(cache)), "Changed probe input or corrupted cache")
        with np.load(cache) as f:
            arrays = tuple(f[k] for k in ("state", *CAMS))
    else:
        arrays = encode(paths, features, device)
        np.savez(cache, **dict(zip(("state", *CAMS), arrays, strict=True)))
        write_json(meta, dict(key, sha256=digest(cache)))
    check(all(len(x) == len(features) and np.isfinite(x).all() for x in arrays), "Bad features")
    return cands, plan, {k: i for i, k in enumerate(features)}, arrays

def split_groups(placements, cohorts):
    """Stratify using labels alone, before any probe fit or metric computation."""
    placements = sorted(placements)
    sizes = [{key[0] for task, key, y in rows if task == decision and y == label}
             for rows in cohorts for decision, labels in LABELS.items() for label in labels]
    reps = np.array([[pid in group for group in sizes] for pid in placements], dtype=float)
    rng = np.random.default_rng(PROTOCOL["seed"])
    base = np.arange(len(placements)) % N
    # Keep equal fold sizes. Maximize represented folds per class, then balance
    # parent counts. Never tune the partition on features or on predictions.
    best, choice = None, None
    for _ in range(8):
        splits = rng.permuted(np.tile(base, (2048, 1)), axis=1)
        counts = np.eye(N)[splits].transpose(0, 2, 1) @ reps
        missing = (counts == 0).sum((1, 2))
        spread = (counts**2 / np.maximum(1, reps.sum(axis=0))).sum((1, 2))
        i = np.lexsort((spread, missing))[0]
        if best is None or (missing[i], spread[i]) < best:
            best, choice = (missing[i], spread[i]), splits[i]
    return dict(zip(placements, choice.tolist(), strict=True))


def weights(groups, labels):
    """Duplicates such as two normal jaw frames share one position/class vote."""
    n = Counter(zip(groups, labels))
    return np.array([1/n[pair] for pair in zip(groups, labels)])


def similarities(blocks, train):
    """Compute a linear Gram matrix with train-only, blockwise scaling."""
    gram = np.zeros((len(train), len(train)))
    for i, values in enumerate(blocks):
        fitted = values[train].astype(np.float64)
        centered = values - fitted.mean(0)
        if i == 0:
            centered /= np.maximum(1e-6, fitted.std(0))
        scale = np.linalg.norm(centered[train])/np.sqrt(train.sum())
        u = centered / max(1e-6, scale)
        gram += u @ u.T
    return gram / len(blocks)


def probe(rows, indices, arrays, fold, classes):
    """Out-of-group predictions from five folds, no optimizer or ACT updates."""
    samples = [indices[key] for _, key, _ in rows]
    blocks = [x[samples] for x in arrays]
    groups = np.array([k[0] for _, k, _ in rows])
    y = np.array([classes.index(label) for _, _, label in rows], dtype=int)
    loc = np.array([fold[pid] for pid in groups])
    w = weights(groups, y)
    pred = np.full(len(y), -1)
    near = []
    for f in range(N):
        train, test = loc != f, loc == f
        if not test.any() or len(set(y[train])) != len(classes):
            continue
        K = similarities(blocks, train)
        # Balanced kernel ridge, with a constant intercept. The held-out
        # rows influence neither standardization nor weights nor the fit.
        W = w[train] / np.bincount(y[train], weights=w[train])[y[train]]
        W *= len(W)/W.sum()
        dual = np.linalg.solve(K[train][:, train] + 1 + np.diag(PROTOCOL["ridge"]/W),
                               np.eye(len(classes))[y[train]])
        pred[test] = ((K[test][:, train]+1) @ dual).argmax(axis=1)
        for i in np.where(test)[0]:
            # Record visual neighbors for follow-up review, never for fitting.
            j = np.flatnonzero(train & (y != y[i]))
            dist = K[i, i] + np.diag(K)[j] - 2*K[i, j]
            k = int(j[dist.argmin()])
            near.append(dict(distance=float(np.sqrt(max(0, min(dist)))),
                             a=rows[i][1:], b=rows[k][1:]))
    valid = len(y) > 0 and np.all(pred != -1)
    matrix = np.zeros((len(classes),)*2)
    raw = np.zeros_like(matrix, dtype=int)
    ok = pred >= 0
    np.add.at(matrix, (y[ok], pred[ok]), w[ok])
    np.add.at(raw, (y[ok], pred[ok]), 1)
    recall = np.diag(matrix)/np.maximum(1, matrix.sum(1))
    valid = bool(valid and (matrix.sum(1)>0).all())
    predictions = [dict(placement_id=pid, source=src, ms=ms, fold=fold[pid], label=label,
                        predicted=classes[p] if p >= 0 else None)
                   for (_, (pid, src, ms), label), p in zip(rows, pred, strict=True)]
    real = [r for r in predictions if r["source"] == "policy" and
            not (classes == LABELS["C"] and r["placement_id"] == "train_20_01")]
    by_class = {c: dict(n=sum(r["label"] == c for r in real),
                        correct=sum(r["label"] == r["predicted"] == c for r in real))
                for c in classes}
    return dict(complete=valid, parent_only=by_class, confusion=matrix.tolist(), raw_confusion=raw.tolist(),
                recall=dict(zip(classes, recall.tolist())) if valid else {},
                macro_recall=float(recall.mean()) if valid else None,
                min_recall=float(recall.min()) if valid else None,
                predictions=predictions, closest_opposites=sorted(near, key=lambda x: x["distance"])[:5],
                errors=[r for r in predictions if r["predicted"] != r["label"]])


def reasons(n_recovery, folds_per_class, rgb_state):
    result = []
    if n_recovery < PROTOCOL["min_parents"]:
        result.append("insufficient_recovery_parents")
    if not all(n == N for n in folds_per_class.values()):
        result.append("missing_class_in_fold")
    if not rgb_state["complete"]:
        result.append("incomplete_predictions")
    else:
        if rgb_state["macro_recall"] < PROTOCOL["min_macro"]:
            result.append("macro_recall")
        if rgb_state["min_recall"] < PROTOCOL["min_class"]:
            result.append("min_class_recall")
    return result


def assess(examples, fold, indices, arrays, *, screening):
    result = {}
    for task, classes in LABELS.items():
        rows = [e for e in examples if e[0] == task]
        n = len({key[0] for _, key, _ in rows if key[1] == "policy"
                 and not (task == "C" and key[0] == "train_20_01")})
        counts = {label: len({key[0] for _, key, y in rows if y == label}) for label in classes}
        covered = {label: len({fold[key[0]] for _, key, y in rows if y == label}) for label in classes}
        rgb_state = probe(rows, indices, arrays, fold, classes)
        state = probe(rows, indices, arrays[:1], fold, classes)
        failed = reasons(n, covered, rgb_state)
        if screening:
            failed.append("unverified_screen_only")
        result[task] = dict(passed=not failed, reasons=failed, classes=classes, class_parents=counts,
                            folds_per_class=covered, n_recovery=n if not screening else 0,
                            n_candidate=n, rows=len(rows), state=state, rgb_state=rgb_state)
    return result

def pair_visibility(rows, normals, parents):
    """Audit same-position, opposite-action pairs without modifying probe features."""
    pairs = defaultdict(list)
    for task, key, label in rows:
        pairs[task, key[0]].append((key, label))
    report = []
    for (task, pid), samples in pairs.items():
        traces, images = {}, {}
        for (_, role, ms), _ in samples:
            base = parents/"raw"/("act_"+pid) if role == "policy" else normals/"raw"/pid
            if role not in traces:
                with np.load(base/"trace.npz") as f:
                    traces[role] = f["rgb_ms"], f["state"].astype(np.float32)
                images[role] = {c: np.load(base/(c+".npy"), mmap_mode="r") for c in CAMS}
        for j, ((_, src, ms), label) in enumerate(samples):
            for (_, other, ts), target in samples[j+1:]:
                if label == target:
                    continue
                a, = np.flatnonzero(traces[src][0] == ms)
                b, = np.flatnonzero(traces[other][0] == ts)
                pixels = {c: int(np.any(images[src][c][a] != images[other][c][b], axis=2).sum())
                          for c in CAMS}
                delta = abs(traces[src][1][ms//50] - traces[other][1][ts//50])
                report.append(dict(decision=task, placement_id=pid, first=[src, ms, label],
                                   second=[other, ts, target], changed_pixels=pixels,
                                   max_state_delta=float(delta.max())))
    return report



def verify_row(row, cands, seen):
    pid, ms = row["placement_id"], row["branch_ms"]
    src = cands.get(pid)
    check(src is not None and pid not in seen and
          all(row[k] == src[k] for k in ("kind", "parent_id", "parent_sha256", "xy_um", "group")),
          "Unknown, reused, or mismatched physical parent")
    check(row["success"] and row["native_replay"] and row["strict_ms"] >= 1000
          and row["limited_before"] == row["limited_after"] and
          set(row["first_rgb_max_delta"]) == set(CAMS)
          and all(0 <= v <= 1 for v in row["first_rgb_max_delta"].values()), "Unverified physical parent")
    window = next((w for w in src["windows"] if w["ms"] == ms), None)
    check(window is not None and row["window"] == window and window["eligible"]
          and row["role"] == window["role"], "Unmatched handover or role")
    seen.add(pid)


def cohorts(root, candidates, plan):
    cands = {row["placement_id"]: row for row in candidates}
    path = root/"physical.jsonl"
    physical = [json.loads(x) for x in path.read_text().splitlines()]
    check(len({r["id"] for r in physical}) == len(physical), "Repeated physical branch")
    screen, verified, branches, seen = [], [], {}, set()
    for pid, row in cands.items():
        first = next((w for w in row["windows"] if w["eligible"]), None)
        if first:
            screen.extend(plan[pid, first["ms"]])
        screen.extend(plan[pid, "C"])
        verified.extend(plan[pid, "C"])
    for row in physical:
        verify_row(row, cands, seen)
        pid, ms = row["placement_id"], row["branch_ms"]
        check(row["source"] == digest(root/"branches"/row["id"]/"audit.json"), "Wrong trace")
        samples = plan[pid, ms]
        if row["role"] == "recovery":
            verified.extend(samples)
        labels = {task: y for task, key, y in samples if key == (pid, "policy", ms)}
        branches[row["id"]] = dict(placement_id=pid, branch_ms=ms, role=row["role"],
                                   labels=labels, required=list(labels),
                                   first_tcp_delta_mm=row["metrics"]["first_tcp_delta_mm"],
                                   after_brake_delta_mm=row["metrics"].get("after_brake_delta_mm"))
    return screen, verified, branches


def evaluate(root, bank):
    from .placements import freeze
    from .cp5_sources import PARENTS, NORMALS
    candidates, plan, idx, arrays = bank
    folder = root/"diagnostics/observe"
    screen, verified, branches = cohorts(root, candidates, plan)
    fold = split_groups([r["placement_id"] for r in candidates], [verified, screen])
    decisions = assess(verified, fold, idx, arrays, screening=False)
    diagnostic = assess(screen, fold, idx, arrays, screening=True)
    for row in branches.values():
        failed = [task for task in row["required"] if not decisions[task]["passed"]]
        if row["role"] != "recovery":
            failed.append("prevention")
        check(row["required"], "Missing required probe")
        row.update(passed=not failed, reasons=failed)
    freeze(folder/"opposite_pairs.json", pair_visibility(verified, NORMALS, PARENTS))
    result = dict(opposite_pairs_sha256=digest(folder/"opposite_pairs.json"),
                  physical_sha256=digest(root/"physical.jsonl"), protocol=PROTOCOL,
                  checkpoint_sha256=SHA, bank_sha256=digest(folder/"bank.json"),
                  probe_sha256=digest(__file__), optimizer_steps=0, folds=fold,
                  decisions=decisions, branches=branches, screen_only=diagnostic)
    # Convert nested tuples in nearest-pair metadata before comparing to disk.
    freeze(folder/"results.json", json.loads(json.dumps(result, allow_nan=False)))
    for task, data in decisions.items():
        print(task, data["n_recovery"], data["class_parents"], "passed", data["passed"],
              "state", data["state"]["macro_recall"], "RGB+state", data["rgb_state"]["recall"],
              data["reasons"])
    print("Observable physical branches:", sum(row["passed"] for row in branches.values()))


def main():
    from .cp5_sources import ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    bank = prepare(ROOT, args.device)
    print("Unique single observations", len(bank[2]), flush=True)
    if not args.prepare:
        evaluate(ROOT, bank)


if __name__ == "__main__":
    main()

