"""One frozen reserve-only pair per placement for independent CP5 probe diagnostics.

Run with MUJOCO_GL=egl .venv-act/bin/python -m telepix.phase2.cp5_reserve.
Evaluates the exact CP4 checkpoint without training, changing v1 or approving data.
"""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from ..build import HOME
from ..cp3_raw import CAMS, SHAPE, check, digest
from . import cp5_sources as v1, cp5_observe as observe, placements, recorder, replay
from .placements import freeze, read

ROOT = Path("outputs/phase2/cp5/reserve_v1")
PARENTS = ROOT / "parents"
NORMALS = ROOT / "normals"
RESERVE = "fc7889e27596302f0f3d27f09c42d6db1c48f4f9afa969c6f0d7843f2e2b03be"
MODEL = v1.JOB / "train50/epoch_234.pt"
PROBE = v1.ROOT / "diagnostics/observe/results.json"


def protocol():
    rows = placements.load(placements.ROOT, "reserve")
    check(digest(placements.ROOT / "splits/reserve.json") == RESERVE and len(rows) == 25
          and all(r["placement_id"] == f"reserve_{i:02d}_00" and r["split"] == "reserve"
                  for i, r in enumerate(rows)), "Changed reserve split")
    baseline = read(v1.ROOT / "source.json")
    probe = read(PROBE)
    check(probe["protocol"] == observe.PROTOCOL and probe["probe_sha256"] == digest(observe.__file__)
          and probe["physical_sha256"] == digest(v1.ROOT / "physical.jsonl")
          and probe["checkpoint_sha256"] == baseline["checkpoint"] == v1.CHECKPOINT
          and baseline["files_version"] == recorder.fingerprint()
          and baseline["mujoco"] == recorder.mj.__version__
          and baseline["rules_sha256"] == digest(v1.ROOT / "rules.json"),
          "Stale V1 probe, model or physics")
    return dict(version=1, seed=placements.SEED, probe_seed=observe.PROTOCOL["seed"],
                reserve_sha256=RESERVE, placements=rows, split="reserve", training_only=True,
                policy_training=False, optimizer_steps=0, mixed_with_v1=False, training_eligible=False,
                approval=False, retry=False, policy_runs_per_position=1, expert_runs_per_position=1,
                checkpoint=v1.CHECKPOINT, total_steps=200000, execute=4, chunk=20,
                parent_rgb_hz=5, expert_rgb_hz=20, physics_hz=1000, limit_ms=18000,
                probe_sha256=digest(PROBE), observer_sha256=digest(observe.__file__),
                rules_sha256=baseline["rules_sha256"], source_sha256=digest(v1.ROOT / "source.json"),
                probe_protocol=observe.PROTOCOL, decisions=["A_x", "A_y", "A_jaw"],
                goal="Independent confirmation of frozen v1 single-observation diagnostics only",
                fit="Full original v1 verified cohort only, no reserve labels or features for fitting",
                test="First eligible sustained A query for each reserve A parent with matched expert controls",
                controls="Same placement, v1 nearest descent height, close onset and nearest normal closing gap",
                bins=["all", "<=84.5", ">84.5"], gap_mm=84.5,
                acceptance="Report v1 thresholds unchanged, no mixing or training approval")


def config(rows):
    original = read(v1.PARENTS / "config.json")
    check(original["checkpoint"] == v1.CHECKPOINT and original["device"] == "cuda"
          and original["execute"] == 4 and not original["recover"], "CP4 evaluation config changed")
    return dict(original, subset="reserve25", placements=[r["placement_id"] for r in rows])


def _meta(row, cfg):
    if cfg is None:
        return recorder.metadata(row)
    result = recorder.metadata(row, name="act_" + row["placement_id"], kind="policy")
    result["policy"] = cfg
    return result


def _collect(rows, cfg):
    runner = None
    if cfg is not None:
        import torch
        from ..cp4_policy import ACTRunner
        from .train import load_policy
        torch.set_num_threads(1)
        torch.manual_seed(placements.SEED)
        policy, info = load_policy(MODEL, cfg["device"])
        check(info["stats"] == cfg["stats"] and policy.cp4_run["updates"] == cfg["steps"]
              and info["split_sha256"] == v1.TRAIN, "Unexpected checkpoint")
        runner = ACTRunner(policy.requires_grad_(False), info, cfg["execute"])
    np.random.seed(placements.SEED % (2**32))
    for row in rows:
        dest = NORMALS if cfg is None else PARENTS
        meta = _meta(row, cfg)
        r = recorder.collect(dest, meta, render=True, policy=runner)
        result = replay.replay(dest, r["id"])
        check(all(r[k] == v for k, v in result.items()), "Native physics replay mismatch")
        print(r["id"], r["elapsed_ms"], r["failure"] or "strict", flush=True)


def collect():
    plan = protocol()
    check(digest(MODEL) == v1.CHECKPOINT, "CP4 checkpoint changed")
    check((ROOT / "protocol.json").exists() or not (PARENTS.exists() or NORMALS.exists()),
          "Cannot declare protocol after collection")
    freeze(ROOT / "protocol.json", plan)
    rows = plan["placements"]
    cfg = config(rows)
    freeze(PARENTS / "config.json", cfg)
    with ProcessPoolExecutor(7, mp_context=get_context("spawn")) as pool:
        jobs = [pool.submit(_collect, rows[i::n], options)
                for options, n in ((cfg, 3), (None, 4)) for i in range(n)]
        for job in jobs:
            job.result()


def _checked(folder, meta):
    r, trace = recorder.load(folder)
    check(all(r[k] == v for k, v in meta.items()), "Wrong reserve source")
    n = len(trace["action"])
    q = trace["query_ms"]
    end = r["elapsed_ms"]
    expert = r["kind"] == "expert"
    check(np.array_equal(trace["request"][:6], np.tile(np.r_[HOME, 0.], (6, 1)))
          and np.array_equal(trace["ms"], np.r_[np.arange(0, end, 50), end])
          and np.array_equal(trace["executed_ms"], np.diff(trace["ms"]))
          and n == len(trace["ms"])-1 and np.array_equal(q, np.arange(300, end, 200))
          and np.array_equal(trace["rgb_ms"], trace["ms"][:-1] if expert else q)
          and np.array_equal(trace["telemetry_columns"], v1.TELEMETRY)
          and np.array_equal(trace["telemetry"][:, 0], np.arange(1, end+1)), "Bad clocks")
    xy = v1.SOURCE + np.asarray(meta["xy_um"])/1000
    np.testing.assert_allclose(trace["telemetry"][299, 12:14], xy, atol=1e-6, rtol=0)
    for cam in CAMS:
        x = np.load(folder / (cam+".npy"), mmap_mode="r")
        check(x.shape == (len(trace["rgb_ms"]), *SHAPE) and x.dtype == np.uint8, "Wrong RGB")
    if not expert:
        v1.verify_chunks(trace)
    return r, trace


def _candidate(r, t, sha, signals):
    # Never relabel a successful original, an unseen failure mode or missing signal.
    support_hit = r["failure"] == "collision" and "support" in r["detail"]
    before_touch = "touch" not in r["events_ms"] or r["failure"] == "collision"
    if r["success"]:
        group = "success"
    elif r["failure"] not in ("collision", "no_grasp", "drop", "slip", "timeout"):
        group = "unknown_failure"
    elif before_touch and not any(signals.values()) and not support_hit:
        group = "no_signal"
    else:
        return v1._candidate(r, t, sha)
    return dict(placement_id=r["placement_id"], parent_id=r["id"], parent_sha256=sha,
                xy_um=r["xy_um"], kind="excluded", group=group, failure=r["failure"],
                detail=r["detail"], elapsed_ms=r["elapsed_ms"], events_ms=r["events_ms"],
                signals_ms=signals, times_ms=[], windows=[])


def _pair(row):
    pid = row["placement_id"]
    parent = PARENTS / "raw" / ("act_"+pid)
    normal = NORMALS / "raw" / pid
    r, t = _checked(parent, _meta(row, read(PARENTS / "config.json")))
    e, et = _checked(normal, _meta(row, None))
    signals = v1.a_signals(t["telemetry"], t["query_ms"])
    sampled = _candidate(r, t, digest(parent / "audit.json"), signals)
    info = dict(parent_id=r["id"], parent_sha256=sampled["parent_sha256"],
                expert_sha256=digest(normal / "audit.json"), xy_um=row["xy_um"],
                parent_files=read(parent / "audit.json")["files"],
                expert_files=read(normal / "audit.json")["files"], reproduced=True,
                expert_reproduced=True, success=r["success"], failure=r["failure"],
                elapsed_ms=r["elapsed_ms"], queries=len(t["query_ms"]),
                requests=len(t["request"])-6, last_executed_ms=int(t["executed_ms"][-1]),
                used_last_chunk=(len(t["request"])-7) % 4 + 1, A_signals=signals,
                expert_success=e["success"], expert_rows=len(et["action"]),
                expert_A_signals=v1.a_signals(et["telemetry"], et["query_ms"]))
    return sampled, info


def _summary(rows, evidence):
    data = list(evidence.values())
    return dict(counts=dict(Counter(x["group"] for x in rows)),
                kinds=dict(Counter(x["kind"] for x in rows)),
                failures=dict(Counter(x["failure"] or "success" for x in rows)),
                replayed=len(data), experts=len(data),
                policy_successes=sum(x["success"] for x in data),
                expert_successes=sum(x["expert_success"] for x in data),
                expert_A_signals=sum(any(x["expert_A_signals"].values()) for x in data),
                expert_rows=sum(x["expert_rows"] for x in data),
                queries=sum(x["queries"] for x in data), requests=sum(x["requests"] for x in data),
                partial_commands=sum(x["last_executed_ms"] < 50 for x in data),
                partial_chunks=sum(x["used_last_chunk"] < 4 for x in data),
                non_A_with_A_signal=[x["placement_id"] for x in rows if x["kind"] != "A"
                                     and any(evidence[x["placement_id"]]["A_signals"].values())],
                optimizer_steps=0, approved=0)


def _evidence():
    plan = protocol()
    check(plan == read(ROOT / "protocol.json") and digest(MODEL) == v1.CHECKPOINT
          and config(plan["placements"]) == read(PARENTS / "config.json"), "Changed protocol")
    pairs = [_pair(row) for row in plan["placements"]]
    rows = [r for r, _ in pairs]
    info = {r["placement_id"]: p for r, p in pairs}
    text = "".join(json.dumps(r, sort_keys=True, allow_nan=False)+"\n" for r in rows)
    source = dict(version=1, seed=plan["seed"], checkpoint=v1.CHECKPOINT, split="reserve",
                  training_only=True, training_eligible=False, reserve_sha256=RESERVE,
                  stats=read(PARENTS / "config.json")["stats"], protocol_sha256=digest(ROOT/"protocol.json"),
                  policy_sha256=digest(PARENTS/"config.json"), module_sha256=digest(__file__),
                  candidates_sha256=v1.sha256(text.encode()).hexdigest(),
                  mujoco=recorder.mj.__version__, files_version=recorder.fingerprint(),
                  placements=info, summary=_summary(rows, info))
    return rows, text, source


def read_candidates():
    rows, text, source = _evidence()
    check(read(ROOT / "source.json") == source and (ROOT / "candidates.jsonl").read_text() == text,
          "Changed reserve metadata, evidence or candidates")
    return rows


def _freeze():
    _, text, source = _evidence()
    path = ROOT / "candidates.jsonl"
    if path.exists():
        check(path.read_text() == text, "Changed candidates")
    else:
        path.write_text(text)
    freeze(ROOT / "source.json", source)
    print(json.dumps(source["summary"], indent=2))


if __name__ == "__main__":
    collect()
    _freeze()

