"""Immutable episode logs. Training views and ACT inference have distinct image rates."""

from contextlib import nullcontext
from dataclasses import asdict
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np

from ..build import MODEL
from ..cp3_raw import CAMS, check, digest, write_json
from .bench import SOLAR, Case, make_bench
from .placements import SEED, read
from .runner import LIMIT_MS, WARMUP, Simulation, images, script
from .scene import MANIFEST

HERE = Path(__file__).parent


def fingerprint():
    paths = [MODEL, MANIFEST, *(HERE / (n + ".py") for n in
                               ("bench", "trial", "judge", "runner", "scene")),
             *(HERE.parent / (n + ".py") for n in ("robot", "ik", "cp4_control", "control"))]
    return {f.name: digest(f) for f in paths}


def metadata(row, *, name=None, kind="expert", rail=-3, case=SOLAR, error=(0, 0)):
    return dict(row, id=name or row["placement_id"], kind=kind, case=asdict(case),
                rail_mm=rail, error_mm=list(error), parent_id=None, branch_ms=None,
                warmup_steps=WARMUP, mujoco=mj.__version__, seed=SEED, limit_ms=LIMIT_MS,
                fps=20, physics_hz=1000, files_version=fingerprint())


def create(meta, log=True):
    check(meta["files_version"] == fingerprint() and meta["mujoco"] == mj.__version__
          and meta["limit_ms"] == LIMIT_MS, "Physics version changed. Use a new root.")
    model = make_bench(Case(**meta["case"]), np.asarray(meta["xy_um"])/1000,
                       rail_height=meta["rail_mm"])
    return Simulation(model, log=log)


def verify(folder):
    audit = read(folder / "audit.json")
    check({"trace.npz", "trial.json"} <= audit["files"].keys(), "Incomplete raw episode")
    for name, sha in audit["files"].items():
        check(digest(folder / name) == sha, f"Checksum mismatch {folder}/{name}")
    return read(folder / "trial.json")


def load(folder):
    r = verify(folder)
    with np.load(folder / "trace.npz", allow_pickle=False) as f:
        return r, dict(f)


def signature(data):
    # Include warm start, actuator state, clock, applied forces and controls.
    spec = mj.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mj.mj_stateSize(data.model, spec))
    mj.mj_getState(data.model, data, state, spec)
    return hashlib.sha256(state.tobytes()).hexdigest()


def capture(folder, meta, sim, plan, *, render=True, policy=None):
    """Capture an expert sequence or only the ACT query images for a policy run."""
    from .judge import TELEMETRY
    from collections import defaultdict
    check(not folder.exists() and sim.telemetry is not None, "Expected a new recording")
    check((meta["branch_ms"] or 0) == sim.ms and not sim.done, "Incorrect handover")
    frames = {k: [] for k in CAMS}
    records = defaultdict(list)
    tick0 = sim.ms
    sim.telemetry.clear()
    if policy is not None:
        check(meta["kind"] == "policy" and render and tick0 == 0, "Policy must start at reset")
        policy.reset()
    gen = iter(plan)

    def snapshot():
        data = sim.data
        records["ms"].append(sim.ms)
        records["state"].append(sim.observe())
        records["qpos"].append(data.qpos.copy())
        records["qvel"].append(data.qvel.copy())
        records["tcp_m"].append(data.site("tcp").xpos.copy())
        records["velocity"].append(sim.limiter.velocity.copy())
        records["prev_target"].append(sim.limiter.applied.copy())
        records["signature"].append(signature(data))

    snapshot()
    with (mj.Renderer(sim.model, 240, 320) if render else nullcontext()) as renderer:
        while not sim.done:
            use_act = policy is not None and sim.ms >= WARMUP*50
            if not use_act:
                try:
                    phase, request = next(gen)
                except StopIteration:
                    break
            query = (policy.needs_images if use_act else
                     sim.ms >= WARMUP*50 and (sim.ms-WARMUP*50) % 200 == 0)
            obs = images(renderer, sim.data) if render and (query or policy is None) else None
            if query:
                records["query_ms"].append(sim.ms)
            if use_act:
                phase = "policy"
                try:
                    request = policy.step(records["state"][-1], obs)
                except ValueError as exc:
                    sim.invalid = dict(ms=sim.ms, executed_ms=0, reason=str(exc))
                    break
                if query:
                    records["chunk"].append(policy.last_chunk.copy())
            if obs is not None:
                records["rgb_ms"].append(sim.ms)
                for key in CAMS:
                    frames[key].append(obs[key])
            start = sim.ms
            action = sim.advance(request)
            if action is None:
                break
            records["phase"].append(phase)
            records["request"].append(np.asarray(request).copy())
            records["action"].append(action)
            records["executed_ms"].append(sim.ms-start)
            records["limited"].append(np.abs(action-request) > 1e-10)
            snapshot()
    r = dict(meta, **sim.finish())
    records["time"] = np.array(records["ms"]) / 1000.
    records["telemetry_columns"] = TELEMETRY
    records["telemetry"] = np.asarray(sim.telemetry).reshape(-1, len(TELEMETRY))
    check(len(records["telemetry"]) == sim.ms-tick0, "Missing physics observations")
    if meta["kind"] == "correction":
        end_stage = "descend" if meta["branch_kind"] == "pregrasp" else "align"
        phases = records["phase"]
        r["correction_steps"] = phases.index(end_stage) if end_stage in phases else len(phases)
    folder.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=folder.parent) as tmp:
        staging = Path(tmp) / "record"
        staging.mkdir()
        np.savez_compressed(staging / "trace.npz", **records)
        for name, rgb in frames.items():
            if rgb:
                np.save(staging / (name+".npy"), np.asarray(rgb))
        write_json(staging / "trial.json", r)
        write_json(staging / "audit.json", dict(success=r["success"],
                   files={p.name: digest(p) for p in staging.iterdir()}))
        staging.rename(folder)
    return r


def collect(root, meta, render=True, policy=None):
    folder = root / "raw" / meta["id"]
    if folder.exists():
        result = verify(folder)
        check(all(result[k] == v for k, v in meta.items()), "Changed episode configuration")
        check(not render or all((folder/(k+".npy")).exists() for k in CAMS), "Missing RGB")
        return result
    sim = create(meta)
    plan = script(sim.model, np.asarray(meta["xy_um"])/1000, meta["error_mm"], Case(**meta["case"]))
    return capture(folder, meta, sim, plan, render=render, policy=policy)
