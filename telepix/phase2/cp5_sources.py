"""CP5-1. Freeze CP4 training failures, verify native replay and predeclare forks.

Use only the frozen training bank. Failure outcomes allocate review effort. Window
signals and eligibility use observations available through the given control tick.
No physics, limiter, event clock or camera configuration is changed here.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from ..build import HOME
from ..cp3_raw import CAMS, SHAPE, check, digest
from . import placements, recorder, replay
from .bench import SOURCE, TARGET
from .judge import TELEMETRY
from .placements import freeze, read

ROOT = Path("outputs/phase2/cp5/v1")
NORMALS = placements.ROOT
JOB = Path("outputs/phase2/cp4/act200k")
PARENTS = JOB / "eval/200000/train50"
CHECKPOINT = "5eac977ed968fb1be7f531a9d29acf8d2a0e4de1bebe34ec71cde77829a2a850"
# SHA256 of the ordered (training ID, CP4 audit hash, CP3 audit hash) tuples.
PAIRS = "e77ab506cd2035cf7f5b0cf2e6efd042d8b58752af8fd2c787c71c5e11cd11c6"
TRAIN = "fba66afde09c437b5f933aa37375f171cd855f89596534f927b26a149dedc3a9"
EXPECTED = dict(early=10, clearance=8, both=22, stand=2, supported=3, grasped=4, stalled=1)


def _pair_hash(rows):
    return sha256(json.dumps(sorted(rows)).encode()).hexdigest()


def _parents():
    bank = placements.load(NORMALS)
    check(digest(NORMALS / "splits/train.json") == TRAIN and len(bank) == 50,
          "Not the original CP3 training split")
    ids = [r["placement_id"] for r in bank]
    check({p.name for p in (PARENTS / "raw").iterdir()} == {"act_" + pid for pid in ids},
          "Unexpected evaluation cohort")
    audits = [[pid, digest(PARENTS / "raw" / ("act_" + pid) / "audit.json"),
               digest(NORMALS / "raw" / pid / "audit.json")] for pid in ids]
    check(_pair_hash(audits) == PAIRS, "Original audit SHA changed")
    return sorted(bank, key=lambda r: r["placement_id"])


def _validate(placement, folder, expert):
    r, t = recorder.load(folder)
    expected = recorder.metadata(placement, name=folder.name, kind="expert" if expert else "policy")
    check(all(r[k] == v for k, v in expected.items()) and r["split"] == "train"
          and r["success"] is expert, f"Unexpected source metadata {folder}")
    check(set(read(folder / "audit.json")["files"]) ==
          {"trace.npz", "trial.json", "external.npy", "wrist.npy"}, "Incomplete source audit")
    if not expert:
        check(r["policy"] == read(PARENTS / "config.json"), "Wrong baseline")
        check(r["failure"] not in (None, "control_failed", "unstable"), "Ineligible failure")
    n = len(t["action"])
    end = r["elapsed_ms"]
    check(n > 6 and np.array_equal(t["request"][:6], np.tile(np.r_[HOME, 0.], (6, 1))),
          "Changed warm-up commands")
    check(np.array_equal(t["ms"], np.r_[np.arange(0, end, 50), end])
          and np.array_equal(t["executed_ms"], np.diff(t["ms"])) and len(t["ms"]) == n+1,
          "Missing partial action or clock error")
    check(np.array_equal(t["telemetry_columns"], TELEMETRY)
          and np.array_equal(t["telemetry"][:, 0], np.arange(1, end+1)), "Bad telemetry")
    xy = SOURCE + np.array(placement["xy_um"]) / 1000
    np.testing.assert_allclose(t["telemetry"][299, 12:14], xy, atol=1e-6, rtol=0)
    q = t["query_ms"]
    check(np.array_equal(q, np.arange(300, end, 200))
          and np.array_equal(t["rgb_ms"], t["ms"][:-1] if expert else q), "Wrong query clock")
    for cam in CAMS:
        rgb = np.load(folder / (cam + ".npy"), mmap_mode="r", allow_pickle=False)
        check(rgb.shape == (len(t["rgb_ms"]), *SHAPE) and rgb.dtype == np.uint8, "Camera layout")
    if not expert:
        verify_chunks(t)
    return r, t


def verify_chunks(t):
    chunk = t["chunk"]
    req = t["request"][6:]
    check(chunk.shape == (len(t["query_ms"]), 20, 7) and np.isfinite(chunk).all()
          and 4*(len(chunk)-1) < len(req) <= 4*len(chunk), "ACT chunk length")
    check(np.array_equal(chunk[:, :4].reshape(-1, 7)[:len(req)], req),
          "Mismatch between ACT prediction and pre-limiter requests")


def a_signals(z, queries):
    """All sustained A signals. t milliseconds is telemetry row t-1."""
    dx, dy, h = (z[:, 9:12] - z[:, 12:15]).T
    gap = z[:, 1]
    live = ((z[:, 0] >= 300) & (z[:, 0] < len(z)) & ~np.maximum.accumulate(z[:, 16] > 0)
            & (z[:, 15] > 0) & (h > 0) & (h <= 70) & (np.hypot(dx, dy) <= 50))
    q = np.asarray(queries, dtype=int)
    i = q[:, None] - np.array([101, 51, 1])
    masks = dict(early=(gap <= 84.5) & (h > 10),
                 clearance=(h <= 50) & ((gap - 83)/2 <= abs(dx)))
    return {k: q[(live & mask)[i].all(axis=1)].tolist() for k, mask in masks.items()}


def progress(z):
    origin = z[299, 12:14]
    delta = TARGET - origin
    return ((z[:, 12:14] - origin) @ delta) / (delta @ delta)


def c_signals(z, queries, events):
    if "hold" not in events:
        return []
    p = progress(z)
    q = queries[queries >= events["hold"] + 1000]
    return q[(p[q-1] < .05) & (abs(p[q-1] - p[q-401]) < .01)].tolist()


def _b_windows(z, queries, events):
    # Last supported query, plus the first loaded query after liftoff if available.
    loaded = np.min(z[queries-1, 2:4], axis=1) > 0
    start = events.get("grasp", events["touch"])
    lift = events.get("liftoff", len(z))
    on = queries[loaded & (queries >= start) & (queries < lift) & (z[queries-1, 15] > 0)]
    air = queries[loaded & (queries >= lift) & (z[queries-1, 15] == 0)]
    return air[:1].tolist() + on[-1:].tolist()


def _window(kind, ms, signals, z, events, closure):
    s = z[ms-1]
    dx, dy, h = s[9:12]-s[12:15]
    gap = s[1]
    loaded = min(s[2:4]) > 0
    support = s[15] > 0
    now = [k for k, times in signals.items() if ms in times]
    present = {k for k, v in events.items() if v <= ms}
    ok = 300 <= ms < len(z) and ms % 200 == 100 and "settled" in present
    extra = {}
    if kind == "A":
        ok = (ok and not z[:ms, 16].any() and not {"touch", "grasp", "liftoff"} & present
              and support and 0 < h <= 70 and np.hypot(dx, dy) <= 50)
    elif kind == "B":
        air = "liftoff" in present
        ok = (ok and "touch" in present and loaded and (air != support)
              and not {"hold", "seat"} & present and (not air or "grasp" in present))
        # Weakening is measured before the next request. Merely being partway
        # through an otherwise valid closure is insufficient evidence.
        if air and closure < .031 and min(s[2:4]) < 1:
            now.append("weakening")
        extra["stage"] = "airborne" if air else "grasped" if "grasp" in present else "supported"
    else:
        p = progress(z)
        extra.update(progress=float(p[ms-1]), delta400=float(p[ms-1]-p[ms-401]))
        ok = (ok and "hold" in present and "seat" not in present and loaded and not support
              and s[4] == 0 and s[5] <= 1 and s[6] <= 3 and s[7] >= 50 and "stalled" in now)
    return dict(ms=ms, role="recovery" if now else "prevention", eligible=bool(ok),
                reason=None if ok else "handover_state", signals=now,
                dx_mm=float(dx), dy_mm=float(dy), h_mm=float(h), gap_mm=float(gap),
                margin_mm=float((gap-83)/2-abs(dx)), start_N=float(s[15]),
                left_N=float(s[2]), right_N=float(s[3]), closure=float(closure),
                remaining_ms=18000-ms, **extra)


def _candidate(r, t, parent_sha):
    z, q, ev = t["telemetry"], t["query_ms"], r["events_ms"]
    signals = a_signals(z, q)
    if "hold" in ev:
        kind, group = "C", "stalled"
        signals = dict(stalled=c_signals(z, q, ev))
        times = signals["stalled"][:3]
    elif "touch" in ev and r["failure"] != "collision":
        kind, group = "B", "grasped" if "grasp" in ev else "supported"
        times = _b_windows(z, q, ev)
        signals = {}
    else:
        kind = "A"
        active = [k for k, v in signals.items() if v]
        group = "both" if len(active) == 2 else active[0] if active else "stand"
        if active:
            i = int(np.searchsorted(q, min(signals[k][0] for k in active)))
            times = q[max(i-2, 0):i+1][::-1].tolist()
        else:
            check(r["failure"] == "collision" and "support" in r["detail"], "Unknown A miss")
            times = []
    windows = [_window(kind, ms, signals, z, ev, t["prev_target"][ms//50, 6]) for ms in times]
    return dict(placement_id=r["placement_id"], parent_id=r["id"], parent_sha256=parent_sha,
                xy_um=r["xy_um"], kind=kind, group=group, failure=r["failure"], detail=r["detail"],
                elapsed_ms=r["elapsed_ms"], events_ms=ev, signals_ms=signals, times_ms=times,
                windows=windows)

def _freeze_candidates(root, rows):
    file = root / "candidates.jsonl"
    data = "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows)
    if file.exists():
        check(file.read_text() == data, "Candidate list changed")
    else:
        tmp = file.with_suffix(".tmp")
        tmp.write_text(data)
        tmp.rename(file)
    return digest(file)

CANDIDATES = "20d7e26da75b4eb20f663e3f1ba7aa6907f6ccbe08f901d924e37026e7b0c966"


def _rules():
    return dict(version=1, module_sha256=digest(Path(__file__)), pairs_sha256=PAIRS,
                max_windows=3, max_children_per_parent=1, no_test=True,
                A=dict(offsets_ms=[-100, -50, 0], max_h_mm=70, max_xy_mm=50,
                       early_gap_mm=84.5, early_min_exclusive_h_mm=10,
                       clearance_max_h_mm=50, pcb_width_mm=83, max_margin_mm=0,
                       offsets_queries=[0, -1, -2], stand="diagnosis"),
                B=dict(bilateral=True, order=["airborne_first", "last_supported"],
                       weakening_closure_lt=.031, weakening_min_force_lt_N=1,
                       supported="prevention"),
                C=dict(after_hold_ms=1000, max_progress_exclusive=.05, delta_ms=400,
                       max_abs_delta_exclusive=.01, offsets_queries=[0, 1, 2]),
                pilot=["train_12_00", "train_20_01", "train_24_00", "train_15_00"],
                target_A=dict(early=5, clearance=5, both=10),
                diagnostic=dict(folds=5, min_positions=10, recall=.8, min_class_recall=.7),
                cp6=dict(chunk=20, max_replacement=.2, batch=16, max_per_80=16))


def _locked_rows(root):
    check(digest(root / "candidates.jsonl") == CANDIDATES, "Changed candidates")
    return [json.loads(s) for s in (root / "candidates.jsonl").read_text().splitlines()]


def restore_candidate(row, ms, root=ROOT):
    """Fail closed on a forged parent, unapproved observation or stale prefix."""
    check(row in _locked_rows(root), "Unknown CP5 candidate")
    check(any(w["ms"] == ms and w["eligible"] for w in row["windows"]),
          "Ineligible handover")
    path = PARENTS / "raw" / row["parent_id"]
    check(digest(path / "audit.json") == row["parent_sha256"], "Changed CP4 parent")
    sim = replay.restore(PARENTS, row["parent_id"], ms)
    window = next(w for w in row["windows"] if w["ms"] == ms)
    # The complete prefix has just matched, including 1 kHz telemetry.
    check(sim.ms == ms and not sim.done and sim.limiter.applied[6] == window["closure"],
          "Restored a different handover state")
    return sim


def _stand(sim, pad):
    def bottom(name, sign):
        g = sim.data.geom(name)
        extent = abs(g.xmat.reshape(3, 3)[2]) @ sim.model.geom(name).size
        return float((g.xpos[2] + sign * extent) * 1000)
    top = bottom("support", 1)
    z = bottom(pad, -1)
    return dict(ms=sim.ms, pad=pad, bottom_mm=z, top_mm=top, clearance_mm=z-top)


def _audit(placement):
    pid = placement["placement_id"]
    parent = PARENTS / "raw" / ("act_" + pid)
    expert = NORMALS / "raw" / pid
    r, t = _validate(placement, parent, False)
    e, et = _validate(placement, expert, True)
    info = dict(parent_id=r["id"], parent_sha256=digest(parent / "audit.json"),
                expert_sha256=digest(expert / "audit.json"), xy_um=placement["xy_um"],
                parent_files=read(parent / "audit.json")["files"],
                expert_files=read(expert / "audit.json")["files"])
    row = _candidate(r, t, info["parent_sha256"])
    sim = recorder.create(r)
    replay._prefix(sim, t, len(t["request"]))
    result = sim.finish()
    check(not result["success"] and all(r[k] == v for k, v in result.items()),
          f"Original failure diverged for {pid}")
    if row["group"] == "stand":
        pad = r["detail"].split(": ")[1].split(" / ")[0]
        previous = replay.restore(PARENTS, r["id"], int(t["query_ms"][-1]))
        info["pad_vs_stand"] = [_stand(previous, pad), _stand(sim, pad)]
        check(info["pad_vs_stand"][-1]["clearance_mm"] < 0, "Expected pad interference")
    z, q = et["telemetry"], et["query_ms"]
    check(not any(a_signals(z, q).values()) and not c_signals(z, q, e["events_ms"]),
          "False detection on paired expert")
    post = e["events_ms"]["hold"] + 1000
    expert_progress = float(progress(z)[post-1])
    info.update(reproduced=True, failure=r["failure"], elapsed_ms=r["elapsed_ms"],
                queries=len(t["query_ms"]), requests=len(t["request"])-6,
                last_executed_ms=int(t["executed_ms"][-1]),
                used_last_chunk=(len(t["request"])-7) % 4 + 1,
                expert_progress=expert_progress)
    if row["kind"] == "C":
        info["parent_progress"] = float(progress(t["telemetry"])[r["events_ms"]["hold"]+999])
    return row, info


def _baseline(bank):
    finished = read(JOB / "finished.json")
    config = read(PARENTS / "config.json")
    ids = [r["placement_id"] for r in placements.load(NORMALS)]
    check(finished["sha256"] == config["checkpoint"] == CHECKPOINT
          and finished["steps"] == 200000 and config["steps"] == 193050
          and config["subset"] == "train50" and not config["recover"] and config["execute"] == 4
          and config["limits"] == digest(NORMALS / "reports/limits.json")
          and config["placements"] == ids and len(ids) == len(bank), "Wrong CP4 evaluation")
    check(digest(JOB / "train50/epoch_234.pt") == CHECKPOINT, "Checkpoint changed")
    return dict(version=1, checkpoint=CHECKPOINT, local_steps=193050, total_steps=200000,
                checkpoint_path=str(JOB / "train50/epoch_234.pt"), stats=config["stats"],
                limits=config["limits"], train_sha256=TRAIN, pairs_sha256=PAIRS,
                parents=str(PARENTS), normals=str(NORMALS), mujoco=mj.__version__,
                files_version=recorder.fingerprint(), fps=20, physics_hz=1000,
                execute=4, warmup=6, limit_ms=18000, chunk=20)


def audit(root=ROOT, workers=4):
    bank = _parents()
    source = _baseline(bank)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        paired = list(pool.map(_audit, bank))
    rows = [row for row, _ in paired]
    check(Counter(row["group"] for row in rows) == EXPECTED, "Unexpected signal counts")
    records = {row["placement_id"]: info for row, info in paired}
    info = records.values()
    queries = sum(i["queries"] for i in info)
    requests = sum(i["requests"] for i in info)
    check(queries == 3086 and requests == 12249 and bank == _parents(), "Changed raw inputs")
    summary = dict(counts=EXPECTED, replayed=len(records), experts=len(records),
                   expert_A_signals=0, expert_C_signals=0, requests=requests, queries=queries,
                   partial_commands=sum(i["last_executed_ms"] < 50 for i in info),
                   partial_chunks=sum(i["used_last_chunk"] < 4 for i in info),
                   expert_progress_median=float(np.median([i["expert_progress"] for i in info])),
                   windows=sum(len(row["windows"]) for row in rows),
                   eligible=sum(w["eligible"] for row in rows for w in row["windows"]))
    root.mkdir(exist_ok=True, parents=True)
    freeze(root / "rules.json", _rules())
    check(_freeze_candidates(root, rows) == CANDIDATES, "Changed candidates")
    source.update(placements=records, summary=summary, candidates_sha256=CANDIDATES,
                  rules_sha256=digest(root / "rules.json"))
    freeze(root / "source.json", source)
    return summary


def read_candidates(root=ROOT):
    """Verify the entire source cohort at the start of each processing stage."""
    bank = _parents()
    rows = _locked_rows(root)
    source = read(root / "source.json")
    check(all(source[k] == v for k, v in _baseline(bank).items())
          and source["rules_sha256"] == digest(root / "rules.json")
          and read(root / "rules.json") == _rules() and source["candidates_sha256"] == CANDIDATES,
          "Stale CP5 source or selection rules")
    check(set(source["placements"]) == {r["placement_id"] for r in bank}, "Cohort changed")
    for row in rows:
        pid = row["placement_id"]
        rec = source["placements"][pid]
        check(rec["reproduced"] and all(rec[k] == row[k] for k in
              ("parent_sha256", "parent_id", "xy_um", "elapsed_ms", "failure")), "Stale replay")
        for folder, role in ((PARENTS / "raw" / row["parent_id"], "parent"),
                             (NORMALS / "raw" / pid, "expert")):
            check(digest(folder / "audit.json") == rec[role+"_sha256"]
                  and read(folder / "audit.json")["files"] == rec[role+"_files"], "Stale audit")
            recorder.verify(folder)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(audit(args.root, args.workers), indent=2))
