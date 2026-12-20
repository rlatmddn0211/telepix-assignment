"""Replay submitted pre-limiter commands on CPU without rendering or loading ACT."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from telepix.cp3_raw import check, digest, write_json
from telepix.phase2 import recorder
from telepix.phase2.placements import read

ROOT = Path(__file__).resolve().parents[1] / "results/submission"
METRICS = ROOT / "test100/metrics.json"
TRIALS = ROOT / "test100/trials.csv"
SPLIT = ROOT / "splits/test.json"
ARCHIVE = ROOT / "replay/commands.npz"
MANIFEST = ROOT / "replay/manifest.json"


def published():
    summary = read(METRICS)
    cfg = summary["config"]
    check(summary["attempts"] == summary["exact_replays"] == 100
          and cfg["subset"] == "test100" and cfg["execute"] == 1
          and cfg["split_sha256"] == digest(SPLIT)
          and summary["trials_sha256"] == digest(TRIALS), "Changed test report or split")
    with TRIALS.open(newline="", encoding="utf-8") as f:
        records = list(csv.DictReader(f))
    rows = read(SPLIT)
    check(len(rows) == len(records) == len({r["placement_id"] for r in rows}) == 100,
          "Incomplete trial list")
    trials = {}
    for row, record in zip(rows, records, strict=True):
        pid = row["placement_id"]
        check(row["split"] == "test" and record["placement_id"] == pid
              and row["xy_um"] == [int(record["x_um"]), int(record["y_um"])],
              f"{pid}: report does not match placement")
        trials[pid] = (row, record)
    return cfg, trials


def hashes(actions, telemetry):
    """Hash the post-limiter commands and the complete 1 kHz measurement stream."""
    return np.array([sha256(np.asarray(a, dtype="<f8").tobytes()).hexdigest()
                     for a in (actions, telemetry)])


def pack(raw, cfg, trials):
    """Optional maintainer step. Read the full raw archive once after evaluation."""
    check(not ARCHIVE.exists() and not MANIFEST.exists(), "Replay already published")
    arrays = {}
    for pid, (row, record) in trials.items():
        folder = raw / ("act_" + pid)
        check(digest(folder / "audit.json") == record["audit_sha256"], f"{pid}: changed audit")
        meta, t = recorder.load(folder)  # Includes original trace, timing and RGB file checksums.
        check(meta["policy"] == cfg and all(meta[k] == v for k, v in row.items()),
              f"{pid}: different run")
        arrays[pid + "_request"] = t["request"]
        signatures = bytes.fromhex("".join(t["signature"]))
        arrays[pid + "_signature"] = np.frombuffer(signatures, dtype=np.uint8).reshape(-1, 32)
        arrays[pid + "_hashes"] = hashes(t["action"], t["telemetry"])
        for key in ("audit", "trial"):
            arrays[pid + "_" + key] = np.fromfile(folder / (key + ".json"), dtype=np.uint8)
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ARCHIVE.parent) as tmp:
        stage = Path(tmp) / ARCHIVE.name
        np.savez_compressed(stage, **arrays)
        stage.rename(ARCHIVE)
    write_json(MANIFEST, dict(commands_sha256=digest(ARCHIVE), metrics_sha256=digest(METRICS),
                              trials_sha256=digest(TRIALS), split_sha256=digest(SPLIT),
                              trials=len(trials), commands=sum(len(arrays[p+"_request"]) for p in trials)))
    print(f"Packed {len(trials)} trials in {ARCHIVE.stat().st_size:,} bytes")


def replay(archive, cfg, row, record):
    pid = row["placement_id"]
    audit_bytes = archive[pid + "_audit"].tobytes()
    trial_bytes = archive[pid + "_trial"].tobytes()
    check(sha256(audit_bytes).hexdigest() == record["audit_sha256"]
          and sha256(trial_bytes).hexdigest() == json.loads(audit_bytes)["files"]["trial.json"],
          f"{pid}: audit or trial mismatch")
    meta = json.loads(trial_bytes)
    check(meta["policy"] == cfg and meta["kind"] == "policy" and meta["parent_id"] is None
          and all(meta[k] == v for k, v in row.items()), f"{pid}: changed run metadata")
    requests = archive[pid + "_request"]
    signatures = archive[pid + "_signature"]
    n = len(requests)
    check(requests.dtype == np.float64 and requests.shape == (n, 7) and np.isfinite(requests).all()
          and n == int(record["queries"]) + meta["warmup_steps"]
          and signatures.shape == (n + 1, 32) and signatures.dtype == np.uint8,
          f"{pid}: invalid commands or signatures")

    sim = recorder.create(meta)
    actions = []
    for i, signature in enumerate(signatures):
        check(sim.ms == min(50*i, meta["elapsed_ms"])
              and recorder.signature(sim.data) == signature.tobytes().hex(),
              f"{pid}: integration state differs at {sim.ms} ms")
        if i < n:
            command = sim.advance(requests[i])
            check(command is not None, f"{pid}: command refused at tick {i}")
            actions.append(command.copy())
    check(sim.done and np.array_equal(hashes(actions, sim.telemetry), archive[pid + "_hashes"]),
          f"{pid}: incomplete replay or changed limiter/telemetry")
    result = sim.finish()
    terminal = result["failure"] or "success"
    check(all(meta[k] == v for k, v in result.items()) and terminal == record["terminal"]
          and result["elapsed_ms"] == int(record["elapsed_ms"])
          and result["success"] == int(record["success"]), f"{pid}: changed result")
    return n, terminal, sim.ms


def run_trial(case):
    # Each process opens its own read-only handle and resets its own simulation.
    with np.load(ARCHIVE, allow_pickle=False) as archive:
        return replay(archive, *case)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--all", action="store_true", help="Replay every submitted trial")
    choice.add_argument("--trial", help="Placement ID, defaults to the first row")
    choice.add_argument("--pack-from", type=Path, metavar="RAW", help="Maintainer: package original logs")
    args = parser.parse_args()
    cfg, trials = published()
    if args.pack_from:
        pack(args.pack_from, cfg, trials)
        return
    if args.trial and args.trial not in trials:
        parser.error("Unknown trial ID")
    manifest = read(MANIFEST)
    check(manifest["commands_sha256"] == digest(ARCHIVE)
          and manifest["metrics_sha256"] == digest(METRICS)
          and manifest["trials_sha256"] == digest(TRIALS)
          and manifest["split_sha256"] == digest(SPLIT)
          and manifest["trials"] == len(trials), "Replay archive or published report changed")
    selected = list(trials) if args.all else [args.trial or next(iter(trials))]
    total = 0
    cases = [(cfg, *trials[pid]) for pid in selected]
    with (ProcessPoolExecutor(max_workers=4) if args.all else nullcontext()) as pool:
        results = (pool.map if pool else map)(run_trial, cases)
        for pid, (n, terminal, elapsed) in zip(selected, results, strict=True):
            total += n
            print(f"{pid} verified | {terminal} at {elapsed} ms | {n} commands", flush=True)
    if args.all:
        check(total == manifest["commands"], "Command count mismatch")
    print(f"Exact replays {len(selected)}/{len(selected)} | {total} commands | no inference")


if __name__ == "__main__":
    main()
