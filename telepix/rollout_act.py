"""Run a saved ACT policy in MuJoCo, with no expert, pose feedback or stage inputs."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np
import torch

from .build import MODEL
from .cp3_raw import CAMS, check, digest, write_json
from .cp4_control import CP4Judge, Controller
from .cp4_policy import ACTRunner, PolicyError
from .robot import measure_jaws
from .splits import load_split
from .task import SOCKET, make_model, reset_task

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs/cp3/v1"
EVENTS = ("settled", "grasp", "liftoff", "lift", "hold", "insert",
          "depth23", "release", "retreat", "seated")
TELEMETRY = ("ms", "depth_mm", "radial_mm", "tilt_deg", "left_N", "right_N", "gap_mm")


class RolloutJudge(CP4Judge):
    """Observe the same samples as the judge. Diagnostics never reach the policy."""

    def __init__(self, model):
        super().__init__(model)
        self.telemetry = []
        self.longest_high = self.travel_ms = 0
        self.transport = self.contact_loss = self.held_depth = self.origin = None

    def _assess(self, s):
        super()._assess(s)
        depth = float(1000 * (SOCKET[2] - s.tip_z))
        self.telemetry.append((self._ticks, depth, 1000*s.radial, s.tilt,
                               s.left, s.right, 1000*s.gap))
        self.longest_high = max(self.longest_high, self._high_ms)
        if "liftoff" in self.events_ms:
            xy = self._prev_tip[:2]
            if self.origin is None:
                self.origin = xy.copy()
            moved = np.linalg.norm(xy - self.origin) >= .005
            self.travel_ms = self.travel_ms + 1 if moved else 0
            if self.transport is None and self.travel_ms >= 100:
                self.transport = self._ticks - 99
            if min(s.left, s.right) <= 0 and self.contact_loss is None:
                self.contact_loss = self._ticks
            if "hold" in self.events_ms and min(s.left, s.right) > 0 and s.radial <= .003:
                self.held_depth = depth if self.held_depth is None else max(depth, self.held_depth)

    def diagnostics(self):
        return dict(last_event=next(reversed(self.events_ms), None),
                    first_missing_event=next((k for k in EVENTS if k not in self.events_ms), None),
                    longest_high_ms=self.longest_high, transport_ms=self.transport,
                    first_contact_loss_ms=self.contact_loss, max_centered_held_depth_mm=self.held_depth)


def images(data, renderer):
    frames = {}
    for name in CAMS:
        renderer.update_scene(data, camera=name)
        frames[name] = renderer.render().copy()
    return frames


def run_episode(model, renderer, runner, xy, *, first_images=None):
    """First images may be replaced for the separate camera diagnostic only."""
    start = perf_counter()
    data = reset_task(model, xy)
    judge = RolloutJudge(model)
    control = Controller(model, data, judge=judge)
    runner.reset()
    control.warmup()
    ticks, states, requests, applied, query_ticks, chunks, inference_ms = [], [], [], [], [], [], []
    query_rgb = []
    opening = None
    while not control.done:
        t = control.ticks
        state = np.r_[data.qpos[:6], measure_jaws(model, data)[0]]
        query = runner.needs_images
        frames = None
        if query:
            frames = first_images if not query_ticks and first_images is not None else images(data, renderer)
        before = perf_counter()
        try:
            request = runner.step(state, frames)
        except PolicyError as exc:
            control.abort("control_failed", f"{t} ms: {exc}")
            break
        if query:
            inference_ms.append(1000*(perf_counter()-before))
            query_ticks.append(t)
            chunks.append(runner.last_chunk)
            query_rgb.append([frames[name] for name in CAMS])
        previous = control.applied
        was_high = "hold" in judge.events_ms
        goal = control.advance(request)
        if goal is None:
            break
        if was_high and opening is None and goal[6] < previous[6] - 1e-10:
            opening = t
        ticks.append(t)
        states.append(state)
        requests.append(request)
        applied.append(goal)
    result = control.finish()
    result.update(judge.diagnostics(), commands=len(ticks), queries=len(query_ticks),
                  opening_after_hold_ms=opening, wall_s=perf_counter()-start,
                  mean_inference_ms=float(np.mean(inference_ms)) if inference_ms else None)
    trace = dict(ms=np.asarray(ticks, dtype=int), measured=np.asarray(states).reshape(-1, 7),
                 request=np.asarray(requests).reshape(-1, 7), applied=np.asarray(applied).reshape(-1, 7),
                 query_ms=np.asarray(query_ticks, dtype=int), chunk=np.asarray(chunks).reshape(-1, 20, 7),
                 rgb=np.asarray(query_rgb, dtype=np.uint8).reshape(-1, 2, 240, 320, 3),
                 telemetry_columns=np.asarray(TELEMETRY),
                 telemetry=np.asarray(judge.telemetry).reshape(-1, len(TELEMETRY)))
    return result, trace


def placements(split, run, limit=None):
    """Authenticate CP3 lists. Never open the CP5 test file or regenerate the plan."""
    check(split in ("train10", "train100", "val"), "Unsupported placement list")
    if split == "val":
        check(limit is None and run["subset"] == "train100" and not run["smoke_batches"]
              and run["epoch"] in (5, 10, 15, 20), "Validation requires a full train100 candidate")
    train = load_split(DATA, "train")  # verifies pinned plan, file index, and initialization
    if split != "val":
        info = json.loads((ROOT / f"results/cp3/{split}_meta.json").read_text())
        rows = {r["placement_id"]: r for r in train}
        chosen = [rows[e["id"]] for e in info["episodes"]]
        check(limit is None or 1 <= limit <= len(chosen), "Invalid training limit")
        return chosen[:limit]

    dev = load_split(DATA, "dev")
    manifest = json.loads((DATA / "splits/manifest.json").read_text())
    check(manifest == json.loads((ROOT / "results/cp3/manifest.json").read_text()),
          "Changed CP3 manifest")
    payload = (DATA / "splits/val.json").read_bytes()
    check(sha256(payload).hexdigest() == manifest["files"]["val.json"], "Changed validation list")
    rows = json.loads(payload)
    seen = {(r["x_um"], r["y_um"]) for r in train + dev}
    check(len(rows) == 50, "Missing validation positions")
    for i, row in enumerate(rows):
        rank, cell = divmod(i, 25)
        xy = row["x_um"], row["y_um"]
        check(row["placement_id"] == f"val_{cell:02d}_{rank:02d}"
              and (row["cell"], row["rank"]) == (cell, rank)
              and xy not in seen and row["xy_m"] == [v / 1e6 for v in xy],
              "Foreign or duplicate validation position")
        seen.add(xy)
    return rows


def partner(index):
    rank, cell = divmod(index, 25)
    return 25 * (1-rank) + cell if cell == 12 else 25 * rank + 24 - cell


def swapped_images(model, renderer, xy):
    data = reset_task(model, xy)
    controller = Controller(model, data)
    controller.warmup()
    check(not controller.done, "Partner position did not settle")
    return images(data, renderer)


def evaluate(checkpoint, out, *, split, execute, device, limit=None, swap_first=False, resume=False):
    from .train_act import load_policy

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    check(not swap_first or split == "val", "First-frame swap requires the validation pairs")
    check(resume or not out.exists() or not any(out.iterdir()), "Use --resume or an empty output directory")
    policy, info = load_policy(checkpoint, device)
    runner = ACTRunner(policy, info, execute)
    rows = placements(split, policy.cp4_run, limit)
    ids = [row["placement_id"] for row in rows]
    sources = ("rollout_act", "cp4_policy", "cp4_control", "events", "control", "robot", "task",
               "act_smoke", "train_act", "build", "splits")
    config = dict(checkpoint_sha256=digest(checkpoint), training=policy.cp4_run, cameras=list(CAMS),
                  execute=execute, split=split, swap_first=swap_first, ids=ids,
                  device=device, torch=str(torch.__version__), mujoco=mj.__version__,
                  scene_sha256=digest(MODEL), manifest_sha256=digest(DATA / "splits/manifest.json"),
                  code={k: digest(Path(__file__).with_name(k+".py")) for k in sources})
    manifest = out / "config.json"
    if resume:
        check(json.loads(manifest.read_text()) == config, "Mismatched rollout configuration")
    else:
        write_json(manifest, config)
    run_sha = digest(manifest)
    model = make_model()
    trials = []
    with mj.Renderer(model, 240, 320) as renderer:
        for i, row in enumerate(rows):
            stem = row["placement_id"]
            record = out / (stem + ".json")
            path = out / (stem + ".npz")
            if record.exists():
                result = json.loads(record.read_text())
                check(resume and result["id"] == stem and result["config_sha256"] == run_sha
                      and result["trace_sha256"] == digest(path), "Invalid existing trial")
            else:
                alt = swapped_images(model, renderer, rows[partner(i)]["xy_m"]) if swap_first else None
                result, trace = run_episode(model, renderer, runner, row["xy_m"], first_images=alt)
                temp = path.with_suffix(".tmp")
                with temp.open("wb") as f:
                    np.savez_compressed(f, **trace)
                temp.replace(path)
                result.update(id=stem, config_sha256=run_sha, trace_sha256=digest(path),
                              first_image_source=ids[partner(i)] if swap_first else stem)
                write_json(record, result)
            trials.append(result)
            print(stem, result["stop_reason"], result["elapsed_ms"], "ms", flush=True)

    summary = dict(split=split, swap_first=swap_first, config_sha256=run_sha,
                   attempts=len(trials), successes=sum(int(r["success"]) for r in trials),
                   outcomes=dict(Counter(r["stop_reason"] for r in trials)),
                   reached={k: sum(k in r["events_ms"] for r in trials) for k in EVENTS},
                   missing=dict(Counter(r["first_missing_event"] for r in trials if not r["success"])))
    write_json(out / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=("train10", "train100", "val"), default="train10")
    parser.add_argument("--limit", type=int, help="First N placements for training diagnostics only")
    parser.add_argument("--execute", choices=(1, 4), type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--swap-first", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    print(json.dumps(evaluate(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
