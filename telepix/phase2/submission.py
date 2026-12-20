"""Export one fixed ACT policy or evaluate it from reset with exact command replay.

Run from the repository root. train2 is a diagnostic on the first two training
placements. Only request test100 after choosing and freezing the model and mode.
"""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from tools import phase2_exp4_eval as ev
from ..cp3_raw import check, digest
from . import placements, recorder, replay
from .cp5_sources import CHECKPOINT as CP4, TRAIN
from .placements import freeze, read

FORMAT = "oresat-act-inference-v1"
MODES = {f"exec{n}_{mode}": (n, mode) for n, mode in ev.CONDITIONS}
# CP3 splits/manifest.json. The training and evaluation manifests are independent.
TEST = "d9dabf289fe64333773bd16e7e6ae93a230fb6be4a2b937e43711e4c23da0226"
SUBSETS = {"train2": ("train", TRAIN, 2), "test100": ("test", TEST, 100)}
OUTPUT = Path("outputs/phase2/submission")
RESULTS = Path("results/submission")


def fingerprint(bundle):
    """Bind the execution mode and normalization to the exact tensor bytes."""
    metadata = {k: bundle[k] for k in ("format", "source", "mode", "info")}
    sha = hashlib.sha256(json.dumps(metadata, sort_keys=True, allow_nan=False).encode())
    for name, tensor in sorted(bundle["model"].items()):
        data = tensor.detach().cpu().contiguous().numpy()
        sha.update(json.dumps([name, str(data.dtype), data.shape]).encode())
        sha.update(data.tobytes())
    return sha.hexdigest()


def load_bundle(path, mode=None):
    """Use existing training validators only for full training checkpoints."""
    import torch
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if state.get("format") == FORMAT:
        check(mode is None or mode == state["mode"], "Cannot override the exported mode")
        check(state["mode"] in MODES and state["info"]["split_sha256"] == TRAIN
              and state["policy_sha256"] == fingerprint(state), "Corrupt inference package")
        return state
    check(mode in MODES, "Specify --mode for a training checkpoint")
    kind = state["config"]["format"]
    del state
    if kind == "oresat-act-cp6-v1":
        from .cp6_train import load_state
    elif kind == "oresat-act-exp5-v1":
        from .exp5_train import load_state
    elif kind == "oresat-act-v1":
        from .train import checkpoint as load_state
        check(digest(path) == CP4, "Expected the original CP4 checkpoint")
    else:
        raise ValueError("Unknown training checkpoint")
    state = load_state(path)
    info = {k: state["info"][k] for k in ("split_sha256", "fps", "chunk", "floor", "stats")}
    check(info["split_sha256"] == TRAIN, "Unknown training split")
    source = dict(checkpoint=digest(path), steps=state["updates"],
                  arm=state["config"].get("arm", "base"), training_format=kind)
    bundle = dict(format=FORMAT, source=source, mode=mode, info=info, model=state["model"])
    bundle["policy_sha256"] = fingerprint(bundle)
    return bundle


def export(path, mode, destination):
    import torch
    check(not destination.exists(), f"Choose a new output file, {destination} exists")
    bundle = load_bundle(path, mode)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / "policy.pt"
        torch.save(bundle, staged)
        check(load_bundle(staged)["policy_sha256"] == bundle["policy_sha256"],
              "Export round-trip mismatch")
        staged.rename(destination)
    print(json.dumps(dict(bundle["source"], path=str(destination), sha256=digest(destination),
                          policy_sha256=bundle["policy_sha256"], mode=mode), indent=2))


def bank(subset):
    """Read the locked CP3 split or reconstruct it on a clean checkout."""
    split, expected, count = SUBSETS[subset]
    path = placements.ROOT / "splits" / f"{split}.json"
    if path.is_file():
        check(digest(path) == expected, "Changed CP3 placement bank")
        rows = read(path)
    elif split == "train":
        # Keep smoke runs independent of all held-out placements, even without CP3.
        rows = [dict(placement_id=f"train_{cell:02}_00", split="train", cell=cell,
                     rank=0, xy_um=xy) for cell, xy in ((12, [600, -600]), (0, [-6768, -9184]))]
    else:
        rows = placements.generate()[split]
        encoded = (json.dumps(rows, indent=2, allow_nan=False) + "\n").encode()
        check(hashlib.sha256(encoded).hexdigest() == expected, "Cannot reconstruct CP3 split")
    rows = rows[:count]
    check(len({r["placement_id"] for r in rows}) == count
          and all(r["split"] == split for r in rows), "Invalid placements")
    return rows


def trial(row, cfg, runner, out):
    meta = recorder.metadata(row, name="act_" + row["placement_id"], kind="policy")
    meta["policy"] = cfg
    folder = ev.capture(out, meta, runner)
    result, trace = recorder.load(folder)
    check(all(result[k] == v for k, v in meta.items()), "Recording configuration changed")
    ev.audit(result, trace, folder)
    fresh = replay.replay(out, result["id"])
    check(all(result[k] == v for k, v in fresh.items()), "Replayed result changed")
    events = dict(result["events_ms"])
    contact = np.flatnonzero(trace["telemetry"][:, 16])
    if contact.size:
        events["pad_contact"] = int(contact[0]) + 1
    timing = read(folder / "timing.json")
    queries = len(trace["query_ms"])
    check(len(timing["inference_ms"]) == len(timing["render_and_policy_ms"]) == queries,
          "Missing timing data")
    record = dict(placement_id=row["placement_id"], x_um=row["xy_um"][0], y_um=row["xy_um"][1],
                  terminal=result["failure"] or "success", success=int(result["success"]),
                  detail=result["detail"], elapsed_ms=result["elapsed_ms"], queries=queries,
                  peak_lift_mm=result["peak_lift_mm"], final_error_mm=result["final_error_mm"],
                  max_verify_error_mm=result["max_verify_error_mm"],
                  limited_fraction=result["limiter"]["fraction"],
                  **{name + "_ms": events.get(name) for name in ev.EVENTS},
                  audit_sha256=digest(folder / "audit.json"))
    return record, timing


def report(records, timings, cfg, destination):
    count = len(records)
    check(count == SUBSETS[cfg["subset"]][2] and len(timings) == count, "Incomplete run")
    successes = sum(r["success"] for r in records)
    summary = dict(config=cfg, attempts=count, successes=successes, success_rate=successes / count,
                   reasons=dict(Counter(r["terminal"] for r in records)),
                   reached={k: sum(r[k+"_ms"] is not None for r in records) for k in ev.EVENTS},
                   exact_replays=count, request_checks=count,
                   capture_seconds=sum(t["capture_seconds"] for t in timings))
    for key in ("inference_ms", "render_and_policy_ms"):
        times = np.concatenate([t[key] for t in timings])
        summary[key] = dict(n=len(times), median=float(np.median(times)),
                            p95=float(np.quantile(times, .95)), maximum=float(times.max()),
                            over_50_ms=int((times > 50).sum()))
    with TemporaryDirectory() as tmp:
        ev.save_csv(Path(tmp), records)
        data = (Path(tmp) / "trials.csv").read_bytes()
    summary["trials_sha256"] = hashlib.sha256(data).hexdigest()
    csv = destination / "trials.csv"
    if csv.exists():
        check(csv.read_bytes() == data, "Existing report differs, choose another --results-root")
    else:
        ev.save_csv(destination, records)
    freeze(destination / "metrics.json", summary)
    print(f"{successes}/{count} success, {count} exact replays, report in {destination}", flush=True)


def run(args):
    import torch
    from ..act_smoke import build_policy
    from ..cp4_policy import ACTRunner, ENSEMBLE_DECAY

    torch.set_num_threads(1)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    bundle = load_bundle(args.checkpoint, args.mode)
    execute, ensemble = MODES[bundle["mode"]]
    policy = build_policy(device)
    policy.load_state_dict(bundle["model"], strict=True)
    runner = ev.Timed(ACTRunner(policy, bundle["info"], execute, ensemble=ensemble))
    out = args.output_root / args.split
    destination = ((args.results_root or RESULTS) / args.split
                   if args.results_root or args.split == "test100" else out / "report")
    cfg = dict(bundle["source"], subset=args.split, split_sha256=SUBSETS[args.split][1],
               policy_sha256=bundle["policy_sha256"], mode=bundle["mode"], device=device,
               execute=execute, ensemble=ensemble, recover=False,
               decay=ENSEMBLE_DECAY if ensemble.endswith("_exp") else None,
               runner_sha256=digest(Path(__file__).parents[1] / "cp4_policy.py"),
               **{k: v for k, v in bundle["info"].items() if k != "split_sha256"},
               train_sha256=TRAIN)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "eval.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # A resumed run cannot replace the model or change the mode after seeing results.
        freeze(out / "config.json", cfg)
        rows = bank(args.split)
        records, timings = [], []
        for i, row in enumerate(rows, 1):
            record, timing = trial(row, cfg, runner, out)
            records.append(record)
            timings.append(timing)
            print(f"{i}/{len(rows)} {row['placement_id']} verified", flush=True)
        report(records, timings, cfg, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    save = commands.add_parser("export", help="Package inference weights, execution mode and stats")
    save.add_argument("--checkpoint", type=Path, required=True)
    save.add_argument("--mode", choices=MODES, required=True)
    save.add_argument("--out", type=Path, required=True)
    evaluate = commands.add_parser("run", help="Evaluate the specified frozen configuration")
    evaluate.add_argument("--checkpoint", type=Path, required=True)
    evaluate.add_argument("--mode", choices=MODES, help="Required only for full training checkpoints")
    evaluate.add_argument("--split", choices=SUBSETS, required=True)
    evaluate.add_argument("--device", choices=("cpu", "cuda"))
    evaluate.add_argument("--output-root", type=Path, default=OUTPUT)
    evaluate.add_argument("--results-root", type=Path, help="Write reports under this directory")
    args = parser.parse_args()
    if args.command == "export":
        export(args.checkpoint, args.mode, args.out)
    else:
        run(args)


if __name__ == "__main__":
    main()
