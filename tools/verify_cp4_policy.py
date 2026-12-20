"""Recheck the CP4 train10 rollouts, offline/live input equivalence and reloads."""

import argparse
from collections import Counter
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from telepix.act_smoke import CAMERAS, STATE
from telepix.cp3_dataset import ACTDataset
from telepix.cp3_raw import CAMS, INIT, check, digest, write_json
from telepix.cp4_control import Controller
from telepix.cp4_policy import ACTRunner, HistoryDataset
from telepix.robot import measure_jaws
from telepix.rollout_act import DATA, images, placements, run_episode
from telepix.task import make_model, reset_task
from telepix.train_act import load_policy


def read(path):
    return json.loads(path.read_bytes())


@torch.inference_mode()
def compare_inputs(policy, info, model, renderer, xy, execute):
    """Use a fresh simulator and LeRobot from disk, with independent observations."""
    data = reset_task(model, xy)
    controller = Controller(model, data)
    controller.warmup()
    runner = ACTRunner(policy, info, execute)
    base = ACTDataset(DATA / policy.cp4_run["subset"])
    dataset = HistoryDataset(base) if runner.history else base
    row = dataset[0]
    frames = images(data, renderer)
    measured = np.r_[data.qpos[:6], measure_jaws(model, data)[0]]
    requests = [runner.step(measured, frames)]
    for _ in range(execute-1):
        requests.append(runner.step(measured))
    live = runner._observation(frames)
    check(set(live) == {*CAMERAS, STATE}, "Unexpected ACT inputs")
    torch.testing.assert_close(live[STATE][0].cpu(), row[STATE], rtol=0, atol=0)
    # Compare preprocessing on identical bytes separately from fresh EGL rendering.
    folder = DATA / "raw" / info["episodes"][0]["id"]
    recorded = {cam: np.load(folder / f"{cam}.npy", mmap_mode="r")[INIT].copy()
                for cam in frames}
    offline = runner._observation(recorded)
    pixels = {}
    for key in CAMERAS:
        torch.testing.assert_close(offline[key][0].cpu(), row[key], rtol=0, atol=0)
        cam = key.split(".")[-1]
        delta = abs(frames[cam].astype("i2") - recorded[cam])
        check(delta.max() <= 1, f"New render differs from CP3 by over one level: {key}")
        pixels[cam] = dict(max_uint8_delta=int(delta.max()), changed_channels=int(np.count_nonzero(delta)))
    obs = live
    policy.reset()
    official = torch.stack([policy.select_action(obs)[0] for _ in range(execute)])
    target = base.denormalize_action(official.cpu()).double().numpy()
    np.testing.assert_array_equal(target, requests)
    return dict(inputs=list(live), identical_preprocessing=True, rerender=pixels,
                state_dim=live[STATE].shape[1],
                official_actions_matched=execute, updates=policy.cp4_run["updates"])


def check_saved(folder, rows, config):
    summary = read(folder / "summary.json")
    sha = digest(folder / "config.json")
    check(config["ids"] == [r["placement_id"] for r in rows] and config["execute"] == 4
          and not config["swap_first"] and summary["config_sha256"] == sha, "Wrong run")
    cases = []
    for name in config["ids"]:
        row = read(folder / f"{name}.json")
        trace = folder / f"{name}.npz"
        check(row["id"] == name and row["config_sha256"] == sha and digest(trace) == row["trace_sha256"],
              f"Invalid evidence for {name}")
        n = row["commands"]
        with np.load(trace, allow_pickle=False) as f:
            np.testing.assert_array_equal(f["ms"], np.arange(300, row["elapsed_ms"], 50))
            np.testing.assert_array_equal(f["query_ms"], f["ms"][::4])
            np.testing.assert_array_equal(f["request"], f["chunk"][:, :4].reshape(-1, 7)[:n])
            check(len(f["measured"]) == len(f["request"]) == len(f["applied"]) == n
                  and f["chunk"].shape == (row["queries"], 20, 7)
                  and all(np.isfinite(f[k]).all() for k in f.files if k != "telemetry_columns"),
                  "Bad action or observation trace")
        check(row["stop_reason"] == ("success" if row["success"] else row["failure"])
              and row["stop_reason"] not in ("unstable", "control_failed", "path_limit")
              and row["limiter"]["peak_speed_rad_s"] <= .6 + 1e-10
              and row["limiter"]["peak_accel_rad_s2"] <= 1.2 + 1e-10
              and row["limiter"]["max_delta_closure"] <= .08 + 1e-10, "Controller fault")
        cases.append(row)
    check(summary["attempts"] == len(cases) == 10 and summary["successes"] == sum(r["success"] for r in cases)
          and summary["outcomes"] == dict(Counter(r["stop_reason"] for r in cases)), "Invalid totals")
    return dict(summary=summary, commands=sum(r["commands"] for r in cases),
                limited=sum(r["limiter"]["limited"] for r in cases),
                queries=sum(r["queries"] for r in cases), trials=cases)


class RecordedRenderer:
    """Feed recorded RGB only. Simulator state, predictions and controls are recomputed."""

    def __init__(self, rgb):
        self.frames = iter((cam, frame) for pair in rgb for cam, frame in zip(CAMS, pair, strict=True))

    def update_scene(self, data, camera):
        name, self.image = next(self.frames)
        check(camera == name, "Wrong camera order")

    def render(self):
        return self.image


def replay_cameras(folder, rows, results, model, runner):
    for row, prior in zip(rows, results["trials"], strict=True):
        with np.load(folder / (prior["id"] + ".npz"), allow_pickle=False) as saved:
            fresh, trace = run_episode(model, RecordedRenderer(saved["rgb"]), runner, row["xy_m"])
            for key, value in fresh.items():
                if key not in ("mean_inference_ms", "wall_s"):
                    check(value == prior[key], f"Recomputed result changed: {key}")
            for key in trace:
                np.testing.assert_array_equal(trace[key], saved[key])
    return len(rows)


def verify(root, device):
    folder = root / "rgb_rollout"
    config = read(folder / "config.json")
    checkpoint = root / "train/one_epoch/latest.pt"
    check(digest(checkpoint) == config["checkpoint_sha256"], "Weights changed")
    for name, expected in config["code"].items():
        check(digest(Path("telepix") / f"{name}.py") == expected, f"Rollout source changed: {name}")
    policy, info = load_policy(checkpoint, device)
    check(policy.cp4_run == config["training"] and policy.cp4_run["updates"] == 170
          and not policy.cp4_run["smoke_batches"], "Inconsistent training run")
    rows = placements("train10", policy.cp4_run)
    xy = rows[0]["xy_m"]
    results = check_saved(folder, rows, config)
    model = make_model()
    with mj.Renderer(model, 240, 320) as renderer:
        inputs = compare_inputs(policy, info, model, renderer, xy, 4)
        prior = results["trials"][0]
        fresh, trace = run_episode(model, renderer, ACTRunner(policy, info), xy)
        # Rendering can change individual channel values by one. Report timing/trajectory
        # drift separately from the exact replay test on the same observed pixels.
        check(fresh["stop_reason"] == prior["stop_reason"] and fresh["events_ms"] == prior["events_ms"],
              f"Changed terminal outcome: {fresh['stop_reason']} at {fresh['elapsed_ms']} ms")
        with np.load(folder / (prior["id"] + ".npz"), allow_pickle=False) as saved:
            overlap = min(len(trace["applied"]), len(saved["applied"]))
            difference = abs(trace["applied"][:overlap] - saved["applied"][:overlap])
            delta = abs(trace["rgb"][0].astype("i2") - saved["rgb"][0])
            check(delta.max() <= 1, "First RGB pair changed by more than one level")
            live = dict(id=prior["id"], elapsed_ms=fresh["elapsed_ms"], stop_reason=fresh["stop_reason"],
                        events_equal=True, original_elapsed_ms=prior["elapsed_ms"], compared_steps=overlap,
                        first_rgb_uint8_max_delta=int(delta.max()),
                        max_applied_rad_delta=float(difference[:, :6].max()),
                        max_applied_closure_delta=float(difference[:, 6].max()))
        exact = replay_cameras(folder, rows, results, model, ACTRunner(policy, info))
        hist_path = root / "train/history100/epoch_001.pt"
        hist, hist_info = load_policy(hist_path, device)
        history = compare_inputs(hist, hist_info, model, renderer, xy, 1)
        check(history["state_dim"] == 14 and hist.cp4_run["smoke_batches"] == 1, "Missing history test")
        history_trial, _ = run_episode(model, renderer, ACTRunner(hist, hist_info, 1), xy)
        check(history_trial["commands"] == history_trial["queries"] > 0
              and history_trial["failure"] != "control_failed", "Bad single-action execution")
    return dict(integration_passed=True, verification_only=True, checkpoint_sha256=digest(checkpoint),
                one_epoch=read(checkpoint.parent / "epoch_001.json"), first_observation=inputs,
                recorded_rgb_exact_replays=exact, fresh_render=live, history_first_observation=history,
                history_single_action_trial=history_trial, **results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/cp4_verify"))
    parser.add_argument("--out", type=Path, default=Path("results/cp4/rollout.json"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    result = verify(args.root, args.device)
    write_json(args.out, result)
    print(result["summary"], result["first_observation"], result["history_first_observation"])
