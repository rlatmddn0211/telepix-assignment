"""Measure CP4 throughput on CP3 train100. No optimizer, updates or checkpoints."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader

from telepix.act_smoke import CAMERAS, SEED, STATE, build_policy
from telepix.cp3_dataset import ACTDataset


def summary(samples):
    values = np.asarray(samples) * 1000
    return dict(n=len(samples), mean=float(values.mean()), median=float(np.median(values)),
                p95=float(np.percentile(values, 95)))


def profile(root):
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    data = ACTDataset(root / "train100")
    loader = iter(DataLoader(data, batch_size=16, shuffle=True, num_workers=0,
                             generator=torch.Generator().manual_seed(SEED)))
    policy = build_policy("cuda")
    policy.train()
    original = [x._version for x in policy.parameters()]
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    loading, compute, total = [], [], []
    for i in range(3 + 16):
        start = perf_counter()
        batch = {k: v.cuda() for k, v in next(loader).items()}
        torch.cuda.synchronize()
        ready = perf_counter()
        policy.zero_grad(set_to_none=True)
        loss, _ = policy(batch)
        loss.backward()
        torch.cuda.synchronize()
        end = perf_counter()
        if not torch.isfinite(loss).item():
            raise ValueError("Nonfinite loss")
        if i >= 3:
            loading.append(ready-start)
            compute.append(end-ready)
            total.append(end-start)
    peak = torch.cuda.max_memory_allocated()
    policy.zero_grad(set_to_none=True)
    policy.eval()
    obs = {k: batch[k][:1] for k in (*CAMERAS, STATE)}
    latency = []
    with torch.inference_mode():
        for i in range(5 + 30):
            start = perf_counter()
            chunk = policy.predict_action_chunk(obs)
            actions = data.denormalize_action(chunk.float()).cpu()
            torch.cuda.synchronize()
            end = perf_counter()
            if not torch.isfinite(actions).all():
                raise ValueError("Nonfinite prediction")
            if i >= 5:
                latency.append(end-start)
    if original != [x._version for x in policy.parameters()]:
        raise RuntimeError("Parameters modified")
    return dict(device=torch.cuda.get_device_name(), torch=torch.__version__,
                lerobot=version("lerobot"), seed=SEED, dtype="float32", tf32=False,
                dataset="train100", batch_size=16, workers=0, optimizer_steps=0,
                peak_allocated_gib=peak/2**30, load_and_copy_ms=summary(loading),
                forward_backward_ms=summary(compute), total_batch_ms=summary(total),
                gpu_obs_to_cpu_chunk_ms=summary(latency))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/cp3/v1"))
    parser.add_argument("--out", type=Path, default=Path("outputs/cp4_timing.json"))
    args = parser.parse_args()
    report = json.dumps(profile(args.root), indent=2, allow_nan=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report + "\n")
    print(report)
