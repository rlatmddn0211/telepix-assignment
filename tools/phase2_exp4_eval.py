"""Experiment 4. Frozen CP6 Base 300K, fixed inference modes, independent native replay.

Run from the repository root with PYTHONPATH=. MUJOCO_GL=egl and .venv-act/bin/python.
The autonomous run uses two training placements (smoke) and the frozen val20 bank.
The optional release diagnostic uses ten expert training prefixes and stays separate.
"""
import argparse
from collections import Counter
import csv
import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from telepix.build import HOME
from telepix.cp3_raw import CAMS, SHAPE, check, digest, write_json
from telepix.phase2 import recorder, replay
from telepix.phase2.cp6_eval import JOB, Task, cohort
from telepix.phase2.judge import TELEMETRY
from telepix.phase2.overnight import now
from telepix.phase2.placements import ROOT, freeze, read
from telepix.phase2.runner import LIMIT_MS, WARMUP

OUTPUT = Path("outputs/phase2/exp4")
RESULTS = Path("results/phase2/exp4")
MODEL = JOB / "base/step_300000.pt"
CHECKPOINT = "bc77671ff234f5040190507bc65d4587b62acee1a9f209c38ad3a97e9d9dd5e6"
CONDITIONS = ((4, "none"), (4, "gripper_pair"), (1, "none"),
              (1, "gripper_exp"), (1, "all_exp"))
EVENTS = ("pad_contact", "touch", "grasp", "liftoff", "lift", "hold", "transfer",
          "align", "seat", "release", "retreat", "staged", "strict")


class Timed:
    """Clock the on-demand render and policy calls. Do not change the simulation clock."""

    def __init__(self, runner):
        self.runner = runner

    def reset(self):
        self.runner.reset()
        self.inference_ms = []
        self.render_and_policy_ms = []

    @property
    def last_chunk(self):
        return self.runner.last_chunk

    @property
    def needs_images(self):
        query = self.runner.needs_images
        if query:
            self.query_start = perf_counter()
        return query

    def step(self, measured, images):
        start = perf_counter()
        request = self.runner.step(measured, images)
        if images is not None:
            end = perf_counter()  # ACTRunner has already copied the output to the CPU.
            self.inference_ms.append(1000 * (end - start))
            self.render_and_policy_ms.append(1000 * (end - self.query_start))
        return request


def expected_requests(chunks, n, execute, ensemble):
    """Audit recorded physical forecasts independently using absolute tick indices."""
    check((execute, ensemble) in CONDITIONS, "Undeclared condition")
    check(chunks.shape == ((n + execute - 1) // execute, 20, 7)
          and np.isfinite(chunks).all(), "Malformed raw forecasts")
    ticks = np.arange(n)
    result = chunks[ticks // execute, ticks % execute].copy()
    if ensemble == "gripper_pair":
        old = ticks[execute:]
        result[old, 6] = (result[old, 6] + chunks[old // execute - 1, old % execute + execute, 6]) / 2
    elif ensemble.endswith("_exp"):
        for k in range(n):
            starts = np.arange(max(0, k-19), k+1)
            weight = np.exp(-0.01 * (starts - starts[0]))
            merged = (weight / weight.sum()) @ chunks[starts, k-starts]
            first = 0 if ensemble == "all_exp" else 6
            result[k, first:] = merged[first:]
    return result


def audit(meta, t, folder):
    cfg = meta["policy"]
    end = meta["elapsed_ms"]
    execute = cfg["execute"]
    queries = np.arange(WARMUP * 50, end, 50 * execute)
    check(WARMUP * 50 < end <= LIMIT_MS and not meta.get("invalid"), "Invalid policy execution")
    check(np.array_equal(t["ms"], np.r_[np.arange(0, end, 50), end])
          and np.array_equal(t["executed_ms"], np.diff(t["ms"]))
          and np.array_equal(t["query_ms"], queries)
          and np.array_equal(t["rgb_ms"], queries), "Bad control, image or inference clock")
    check(np.array_equal(t["telemetry_columns"], TELEMETRY)
          and np.array_equal(t["telemetry"][:, 0], np.arange(1, end+1)), "Physics log gap")
    check(np.array_equal(t["request"][:WARMUP], np.tile(np.r_[HOME, 0.], (WARMUP, 1)))
          and np.all(t["phase"][WARMUP:] == "policy"), "Unexpected intervention")
    for cam in CAMS:
        rgb = np.load(folder / f"{cam}.npy", mmap_mode="r", allow_pickle=False)
        check(rgb.shape == (len(queries), *SHAPE) and rgb.dtype == np.uint8, "Unexpected RGB layout")
    requests = t["request"][WARMUP:]
    target = expected_requests(t["chunk"], len(requests), execute, cfg["ensemble"])
    np.testing.assert_allclose(requests, target, rtol=0, atol=1e-12)
    check(np.array_equal(t["limited"], abs(t["action"] - t["request"]) > 1e-10),
          "Limiter log mismatch")


def capture(out, meta, runner):
    """Publish complete recordings with their timing data, including on a resumed job."""
    dest = out / "raw" / meta["id"]
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out) as tmp:
            start = perf_counter()
            recorder.collect(Path(tmp), meta, policy=runner)
            folder = Path(tmp) / "raw" / meta["id"]
            timing = dict(capture_seconds=perf_counter()-start, inference_ms=runner.inference_ms,
                          render_and_policy_ms=runner.render_and_policy_ms)
            write_json(folder / "timing.json", timing)
            marker = read(folder / "audit.json")
            marker["files"]["timing.json"] = digest(folder / "timing.json")
            write_json(folder / "audit.json", marker)
            folder.rename(dest)
    return dest


def baseline_sanity(reference, runner, actual, fresh, folder):
    """Separate fixed-input compatibility from closed-loop re-rendering drift."""
    prior_folder = reference / "raw" / actual["id"]
    prior, trace = recorder.load(prior_folder)
    check(prior["policy"] == read(reference / "config.json")
          and prior["xy_um"] == actual["xy_um"] and prior["split"] == actual["split"],
          "CP6 source mismatch")
    replay.replay(reference, actual["id"])
    audit(prior | {"policy": actual["policy"]}, trace, prior_folder)
    archive = {c: np.load(prior_folder / f"{c}.npy", mmap_mode="r") for c in CAMS}
    runner.reset()
    chunks = []
    for state in trace["state"][WARMUP:-1]:
        obs = None
        if runner.needs_images:
            obs = {c: rgb[len(chunks)].copy() for c, rgb in archive.items()}
        runner.step(state, obs)
        if obs is not None:
            chunks.append(runner.last_chunk.copy())
    error = float(np.abs(trace["chunk"] - np.asarray(chunks)).max())
    check(error <= 5e-7, "CP6 prediction changed on its original inputs")
    exact = all(np.array_equal(fresh[k], trace[k]) for k in
                ("query_ms", "chunk", "request", "action", "signature"))
    n = min(len(trace["chunk"]), len(fresh["chunk"]))
    diff = np.flatnonzero(np.any(fresh["chunk"][:n] != trace["chunk"][:n], axis=(1, 2)))
    when = rgb_delta = None
    if len(diff):
        index = diff[0]
        when = int(trace["query_ms"][index])
        rgb_delta = max(int(np.abs(archive[c][index].astype(int) -
                            np.load(folder / f"{c}.npy", mmap_mode="r")[index]).max()) for c in CAMS)
    return dict(archived_max_prediction_error=error, fresh_closed_loop_exact=int(exact),
                fresh_same_terminal=int(actual["failure"] == prior["failure"]),
                fresh_first_different_query_ms=when, fresh_rgb_max_delta_at_first_diff=rgb_delta)


def trial(row, runner, cfg, out, reference):
    meta = recorder.metadata(row, name="act_" + row["placement_id"], kind="policy")
    meta["policy"] = cfg
    folder = capture(out, meta, runner)
    r, t = recorder.load(folder)
    check(all(r[k] == v for k, v in meta.items()), "Changed recording provenance")
    audit(r, t, folder)
    replay.replay(out, r["id"])
    timing = read(folder / "timing.json")
    queries = len(t["query_ms"])
    check(len(timing["inference_ms"]) == len(timing["render_and_policy_ms"]) == queries,
          "Missing query latency")
    if cfg["execute"] == 4 and cfg["ensemble"] == "none":
        baseline = baseline_sanity(reference, runner.runner, r, t, folder)
    else:
        baseline = {}
    events = dict(r["events_ms"])
    touched = np.flatnonzero(t["telemetry"][:, 16])
    if touched.size:
        events["pad_contact"] = int(touched[0]) + 1
    result = dict(placement_id=r["placement_id"], terminal=r["failure"] or "success",
                  detail=r["detail"], elapsed_ms=r["elapsed_ms"], queries=queries,
                  success=int(r["success"]), peak_lift_mm=r["peak_lift_mm"],
                  max_verify_error_mm=r["max_verify_error_mm"],
                  limited_fraction=r["limiter"]["fraction"],
                  **{name + "_ms": events.get(name) for name in EVENTS},
                  audit_sha256=digest(folder / "audit.json"), **baseline)
    return result, timing


def save_csv(destination, rows):
    destination.mkdir(parents=True, exist_ok=True)
    tempfile = destination / "trials.tmp"
    with tempfile.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tempfile.replace(destination / "trials.csv")


def report(rows, timings, cfg, destination):
    summary = dict(config=cfg, attempts=len(rows), successes=sum(r["success"] for r in rows),
                   reasons=dict(Counter(r["terminal"] for r in rows)),
                   reached={k: sum(r[k+"_ms"] is not None for r in rows) for k in EVENTS},
                   exact_replays=len(rows), request_checks=len(rows),
                   capture_seconds=sum(r["capture_seconds"] for r in timings))
    if (cfg["execute"], cfg["ensemble"]) == (4, "none"):
        summary["cp6_sanity"] = dict(
            exact_archived_physics_replays=len(rows),
            archived_max_prediction_error=max(r["archived_max_prediction_error"] for r in rows),
            fresh_closed_loop_exact=sum(r["fresh_closed_loop_exact"] for r in rows),
            fresh_same_terminal=sum(r["fresh_same_terminal"] for r in rows))
    for name in ("inference_ms", "render_and_policy_ms"):
        times = np.concatenate([r[name] for r in timings])
        summary[name] = dict(n=len(times), median=float(np.median(times)),
                             p95=float(np.quantile(times, .95)), maximum=float(times.max()),
                             over_50_ms=int((times > 50).sum()))
    save_csv(destination, rows)
    freeze(destination / "metrics.json", dict(summary, trials_sha256=digest(destination / "trials.csv")))


def base_policy():
    from telepix.phase2.cp6_train import load_policy
    import torch
    torch.set_num_threads(1)
    check(read(MODEL.with_suffix(".json"))["sha256"] == CHECKPOINT, "Wrong Base 300K checkpoint")
    policy, info = load_policy(MODEL, "cuda")
    check(policy.cp4_run["arm"] == "base" and policy.cp4_run["updates"] == 300000
          and info["split_sha256"] == digest(ROOT / "splits/train.json"),
          "Changed CP6 parent or training split")
    return policy, info


def run(smoke_only):
    from telepix.cp4_policy import ACTRunner
    policy, info = base_policy()
    for subset in ("train2", "val20"):
        bank = "train50" if subset == "train2" else "val20"
        rows, common = cohort(ROOT, bank)
        rows = rows[:2] if subset == "train2" else rows
        reference = Task("base", 300000, bank).out(JOB)
        base = dict(common, checkpoint=CHECKPOINT, steps=300000, arm="base", device="cuda")
        check(read(reference / "config.json") == base and info["stats"] == common["stats"],
              "Mismatched CP6 baseline configuration")
        for execute, ensemble in CONDITIONS:
            name = f"exec{execute}_{ensemble}"
            out = OUTPUT / subset / name
            cfg = dict(base, subset=subset, placements=[r["placement_id"] for r in rows],
                       execute=execute, ensemble=ensemble,
                       decay=0.01 if ensemble.endswith("_exp") else None,
                       runner_sha256=digest("telepix/cp4_policy.py"))
            freeze(out / "config.json", cfg)
            runner = Timed(ACTRunner(policy, info, execute, ensemble=ensemble))
            print(now(), subset, name, "start", flush=True)
            observations, timings = [], []
            for row in rows:
                result, timing = trial(row, runner, cfg, out, reference)
                observations.append(result)
                timings.append(timing)
                print(now(), subset, name, row["placement_id"], "verified", flush=True)
            report(observations, timings, cfg, RESULTS / subset / name)
            print(now(), subset, name, "complete", len(rows), flush=True)
        if smoke_only:
            return


HANDOVER = 11100
HISTORY_TICKS = 20


def release_capture(dest, meta, renderer, start, runner, reference, saved):
    """Prime on prior observations only. Discard those actions until the fixed handover."""
    from tools.phase2_cp6_handover import duplicate
    from telepix.phase2.runner import images

    sim = duplicate(start)
    runner.reset()
    chunks, queries, requests, actions, states, signatures = [], [], [], [], [], []
    live_rgb = {cam: [] for cam in CAMS}
    start_i = HANDOVER // 50
    for i in range(start_i - HISTORY_TICKS, start_i):
        frame = None
        if runner.needs_images:
            frame = {k: v[i].copy() for k, v in saved.items()}
            queries.append(i * 50)
        runner.step(reference["state"][i], frame)
        if frame is not None:
            chunks.append(runner.last_chunk.copy())
    check(runner.needs_images, "Mid-chunk handover")
    while not sim.done:
        frame = None
        if runner.needs_images:
            queries.append(sim.ms)
            frame = images(renderer, sim.data)
            for cam in CAMS:
                live_rgb[cam].append(frame[cam])
        states.append(sim.observe())
        request = runner.step(states[-1], frame)
        if frame is not None:
            chunks.append(runner.last_chunk.copy())
        goal = sim.advance(request)
        check(goal is not None, "Invalid release request")
        requests.append(request)
        actions.append(goal)
        signatures.append(recorder.signature(sim.data))
    trial_data = dict(meta, result=sim.finish())
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp) / "record"
        stage.mkdir()
        write_json(stage / "trial.json", trial_data)
        np.savez_compressed(stage / "trace.npz", query_ms=queries, chunk=chunks,
                            request=requests, action=actions, state=states, signature=signatures,
                            telemetry=sim.telemetry, **live_rgb)
        write_json(stage / "audit.json", dict(files={p.name: digest(p) for p in stage.iterdir()}))
        stage.rename(dest)


def release_audit(dest, meta, start, saved):
    from tools.phase2_cp6_handover import duplicate

    data, t = recorder.load(dest)
    check(all(data[k] == v for k, v in meta.items()), "Changed handover configuration")
    step = meta["execute"]
    result = data["result"]
    q = np.arange(HANDOVER - HISTORY_TICKS * 50, result["elapsed_ms"], step * 50)
    check(np.array_equal(t["query_ms"], q), "Release query timing mismatch")
    target = expected_requests(t["chunk"], HISTORY_TICKS + len(t["request"]), step, meta["ensemble"])
    np.testing.assert_allclose(target[HISTORY_TICKS:], t["request"], atol=1e-12, rtol=0)
    for cam in CAMS:
        check(t[cam].shape == (int((q >= HANDOVER).sum()), *SHAPE)
              and t[cam].dtype == np.uint8, "Bad handover camera stream")
    delta = max(int(abs(t[c][0].astype(int) - saved[c][HANDOVER // 50]).max()) for c in CAMS)
    check(delta <= 1, "Changed first rendered image")
    sim = duplicate(start)
    for state, request, action, signature in zip(t["state"], t["request"], t["action"],
                                                t["signature"], strict=True):
        check(np.array_equal(sim.observe(), state) and np.array_equal(sim.advance(request), action)
              and recorder.signature(sim.data) == signature, "Handover native replay mismatch")
    check(sim.done and sim.finish() == result and np.array_equal(sim.telemetry, t["telemetry"]),
          "Changed release telemetry or terminal state")
    events = result["events_ms"]
    return dict(placement_id=meta["placement_id"], handover_ms=HANDOVER, first_rgb_max_delta=delta,
                terminal=result["failure"] or "success", detail=result["detail"],
                duration_ms=result["elapsed_ms"]-HANDOVER,
                **{k+"_after_ms": events[k]-HANDOVER if k in events else None
                   for k in ("release", "retreat", "staged", "strict")},
                final_error_mm=result["final_error_mm"], audit_sha256=digest(dest / "audit.json"))


def release_diagnostics():
    """Training-bank-only, seat-to-release diagnostic. Never included in autonomous totals."""
    import mujoco as mj
    from telepix.cp4_policy import ACTRunner

    policy, info = base_policy()
    rows, common = cohort(ROOT, "train50")
    check(common["stats"] == info["stats"], "Wrong normalization")
    subset = "release_train10"
    results = {condition: [] for condition in CONDITIONS}
    for row in rows[:10]:
        pid = row["placement_id"]
        folder = ROOT / "raw" / pid
        expert, ref = recorder.load(folder)
        check(expert["kind"] == "expert" and expert["success"] and expert["split"] == "train"
              and all(expert[k] == v for k, v in row.items()) and HANDOVER in ref["query_ms"]
              and np.array_equal(ref["rgb_ms"], ref["ms"][:-1]), "Wrong training source")
        start = recorder.create(expert)
        replay._prefix(start, ref, HANDOVER // 50)
        check(not start.done and "seat" in start.judge.events_ms
              and "release" not in start.judge.events_ms, "Expected seated, unreleased board")
        saved = {c: np.load(folder / f"{c}.npy", mmap_mode="r") for c in CAMS}
        with mj.Renderer(start.model, 240, 320) as renderer:
            for (step, mode), trials in results.items():
                dest = OUTPUT / subset / f"exec{step}_{mode}" / "raw" / pid
                meta = dict(placement_id=pid, split="train", kind="expert_handover",
                            handover_ms=HANDOVER, forecast_history_ticks=HISTORY_TICKS,
                            checkpoint=CHECKPOINT, execute=step, ensemble=mode,
                            runner_sha256=digest("telepix/cp4_policy.py"),
                            source_audit_sha256=digest(folder / "audit.json"))
                if not dest.exists():
                    runner = ACTRunner(policy, info, step, ensemble=mode)
                    release_capture(dest, meta, renderer, start, runner, ref, saved)
                trials.append(release_audit(dest, meta, start, saved))
                print(now(), subset, step, mode, pid, "verified", flush=True)
    for (step, mode), trials in results.items():
        dest = RESULTS / subset / f"exec{step}_{mode}"
        save_csv(dest, trials)
        counts = {k: sum(t[k+"_after_ms"] is not None for t in trials)
                  for k in ("release", "retreat", "staged", "strict")}
        freeze(dest / "metrics.json", dict(kind="expert_handover", autonomous=False,
               handover_ms=HANDOVER, forecast_history_ticks=HISTORY_TICKS, subset=subset,
               checkpoint=CHECKPOINT, execute=step, ensemble=mode,
               exact_replays=len(trials), reached=counts, trials_sha256=digest(dest / "trials.csv")))
    print(now(), subset, "complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--release-only", action="store_true", help="Train-only expert release diagnostic")
    mode.add_argument("--smoke-only", action="store_true", help="Only run the two training placements")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "eval.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.release_only:
            release_diagnostics()
        else:
            run(args.smoke_only)

