"""Paired +100k ACT runs from the frozen 200k state, with exact mid-epoch resume."""
import argparse
from collections import Counter
import fcntl
import json
from math import ceil
from pathlib import Path
import time

import torch

from ..act_smoke import build_policy
from ..cp3_raw import check, digest, write_json
from ..train_act import BATCH, _restore_rng, _rng_state, _save, _seed, _update
from .cp5_export import MODEL
from .cp5_sources import CHECKPOINT, NORMALS, TRAIN
from .cp6_data import JOB, START, STEPS, matched_data, mix, normal_plan, settings
from .overnight import now
from .placements import freeze, read
from .train import apply_stats, batch, checkpoint, config, verified_data

ARMS = ("base", "recovery")
DEVICE = "cuda"


def verify_optimizer(state, step):
    check(state["state"] and all(int(x["step"]) == step for x in state["state"].values())
          and all(g["lr"] == 1e-5 for g in state["param_groups"]), "AdamW step or LR changed")


def load_state(path):
    path = Path(path)
    marker = read(path.with_suffix(".json"))
    check(marker["sha256"] == digest(path), "Damaged CP6 checkpoint")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    cfg = saved["config"]
    check(cfg["format"] == "oresat-act-cp6-v1" and cfg["parent_sha256"] == CHECKPOINT
          and cfg["arm"] == marker["arm"] in ARMS
          and saved["info"]["split_sha256"] == TRAIN
          and START < saved["updates"] == marker["global_step"] <= START+STEPS,
          "Unexpected CP6 checkpoint")
    verify_optimizer(saved["optimizer"], saved["updates"])
    return saved


def load_policy(path, device):
    saved = load_state(path)
    policy = build_policy(device)
    policy.load_state_dict(saved["model"], strict=True)
    policy.eval()
    policy.reset()
    policy.cp4_run = dict(saved["config"], updates=saved["updates"])
    return policy, saved["info"]


def save(run, state, progress):
    step = state["updates"]
    verify_optimizer(state["optimizer"], step)
    path = run/f"step_{step}.pt"
    _save(path, state)
    marker = dict(progress, sha256=digest(path), checkpoint=str(path))
    write_json(path.with_suffix(".json"), marker)
    write_json(run/"latest.json", marker)
    # Keep all 5k checkpoints plus the latest restart point.
    for old in run.glob("step_*.json"):
        n = int(old.stem.split("_")[1])
        if n < step and n % 5000:
            old.unlink()
            old.with_suffix(".pt").unlink(missing_ok=True)
    return marker


def train(arm, run):
    check(digest(MODEL) == CHECKPOINT, "Frozen 200k model changed")
    data, hashes = verified_data(NORMALS, "train50")
    parent = checkpoint(MODEL)
    parent_cfg = parent["config"]
    apply_stats(data, parent["info"]["stats"])
    check(parent_cfg == config("train50", hashes, DEVICE, parent_cfg["parent_sha256"])
          and data.info == parent["info"], "Changed CP4 code or normal data")
    verify_optimizer(parent["optimizer"], START)
    n = len(data)
    info = data.info
    plan, states = normal_plan(n, parent["rng"]["shuffle"])
    if arm == "recovery":
        recovery, anchors = matched_data(info)
        plan = mix(plan, anchors, recovery, info)
        data = torch.utils.data.ConcatDataset([data, recovery])
    cfg = settings(arm, plan, parent_cfg)
    freeze(run/"config.json", cfg)
    existing = sorted(run.glob("step_*.json"))
    if existing:
        del parent
        saved = load_state(existing[-1].with_suffix(".pt"))
        check(saved["config"] == cfg and saved["info"] == info, "Resume mismatch")
        done = saved["updates"] - START
        counts = Counter(saved["samples"])
        if done == STEPS:
            write_json(run/"finished.json", read(existing[-1]))
            return
    else:
        saved, done, counts = parent, 0, Counter()
        del parent
    check(torch.equal(saved["rng"]["shuffle"], states[ceil(done*BATCH/n)])
          and sum(counts.values()) == done * BATCH, "Incorrect resume cursor")
    generator = _seed(DEVICE)
    policy = build_policy(DEVICE)
    preset = policy.config.get_optimizer_preset()
    optimizer = preset.build(policy.get_optim_params())
    policy.load_state_dict(saved["model"], strict=True)
    optimizer.load_state_dict(saved["optimizer"])
    _restore_rng(saved["rng"], generator)
    del saved
    policy.train()
    print(now(), arm, "resume", START+done, "target", START+STEPS, flush=True)
    start = last = time.monotonic()
    previous, loss = done, 0.
    for i in range(done, STEPS):
        ids = plan[i]
        inputs = batch(data, ids, DEVICE)
        terms = _update(policy, optimizer, inputs, preset.grad_clip_norm)
        loss += terms["loss"]
        k = i+1
        counts["normal"] += BATCH
        for j in ids[ids >= n]:
            counts["normal"] -= 1
            counts[recovery.anchors[j-n]["variant"]] += 1
        if k not in (1, 5, 10, 25, 50) and k % 100:
            continue
        current = time.monotonic()
        progress = dict(arm=arm, updated_at=now(), global_step=START+k, added=k,
                        target=START+STEPS, samples=dict(counts), loss=loss/(k-previous),
                        last_loss=terms["loss"], grad_norm=terms["gradient_norm"],
                        seconds_per_step=(current-last)/(k-previous),
                        avg_seconds_per_step=(current-start)/(k-done),
                        peak_gpu_mb=round(torch.cuda.max_memory_allocated()/2**20))
        write_json(run/"progress.json", progress)
        print(json.dumps(progress), flush=True)
        last, previous, loss = current, k, 0.
        if k == 100 or k % 1000 == 0:
            generator.set_state(states[ceil(k*BATCH/n)])
            state = dict(config=cfg, info=info, samples=dict(counts), updates=START+k,
                         model=policy.state_dict(), optimizer=optimizer.state_dict(),
                         rng=_rng_state(generator, DEVICE))
            marker = save(run, state, progress)
    check(counts == Counter(normal=cfg["normal"], **cfg["recovery"]), "Sample count mismatch")
    write_json(run/"finished.json", marker)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    args = parser.parse_args()
    directory = JOB / args.arm
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/"train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args.arm, directory)
