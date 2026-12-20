"""Phase 2 ACT entry point. Use --check-only for CP3, with no optimizer or checkpoint writes."""

import argparse
from importlib.metadata import version
import json
from math import ceil
from pathlib import Path

import torch
from torch.utils.data import default_collate

from ..act_smoke import CAMERAS, CHUNK, EXECUTE, SEED, STATE, build_policy
from ..cp3_dataset import ACTDataset, read_json
from ..cp3_raw import check, digest, write_json
from ..train_act import BATCH, _restore_rng, _rng_state, _save, _seed, _update
from .dataset import FPS, TASK, TRAIN, file_hashes, selection

FORMAT = "oresat-act-v1"


def verified_data(root, subset):
    """Lock the train bank, exported files, exact readback and physical replay together."""
    check(subset in TRAIN, "Only normal OreSat training subsets are eligible")
    path = root / subset
    reports = root / "reports"
    paths = {tag: reports / f"{subset}_{tag}.json" for tag in ("readback", "smoke", "physics")}
    hashes = {tag: digest(p) for tag, p in paths.items()}
    readback = read_json(paths["readback"])
    smoke = read_json(paths["smoke"])
    physics = read_json(paths["physics"])
    check(readback["passed"] and readback["subset"] == subset and readback["training_eligible"]
          and smoke["passed"] and smoke["subset"] == subset and smoke["training_eligible"]
          and smoke["optimizer_steps"] == 0 and physics["passed"]
          and physics["readback_sha256"] == smoke["readback_sha256"] == hashes["readback"],
          "Missing or stale readiness evidence")
    check(not path.is_symlink() and file_hashes(path) == readback["files"], "Export SHA256 mismatch")
    info = read_json(path / "cp3.json")
    check(info["task"] == TASK and info["subset"] == subset and info["training_eligible"]
          and info["fps"] == FPS and info["chunk"] == CHUNK and info["floor"] == 1e-6
          and info["split_sha256"] == digest(root / "splits/train.json"), "Wrong task or split")
    count = 0
    for j, (row, raw) in enumerate(zip(info["episodes"], selection(root, subset), strict=True)):
        n = row["length"]
        check(n > 0 and row == dict(raw, start=count, length=n, episode_index=j), "Changed source")
        filename = row["id"] + ".npy"
        check(digest(root / "readback" / subset / filename) == readback["readback_sha256"][filename],
              "Replayed actions changed")
        count += n
    check(count == info["rows"] == readback["rows"] == smoke["rows"]
          and len(info["episodes"]) == TRAIN[subset] == readback["episodes"] == smoke["episodes"],
          "Readiness evidence refers to other data")
    return ACTDataset(path), hashes


def batches(rows, generator):
    """Every eligible anchor occurs once, even when episodes have unequal lengths."""
    check(rows > 0, "Empty training dataset")
    return torch.randperm(rows, generator=generator).split(BATCH)


def batch(data, indices, device):
    samples = default_collate([data[i] for i in indices.tolist()])
    check(set(samples) == {*CAMERAS, STATE, "action", "action_is_pad"}, "Privileged policy input")
    return {k: x.to(device) for k, x in samples.items()}


def check_only(root, subset, device):
    data, hashes = verified_data(root, subset)
    plan = batches(len(data), torch.Generator().manual_seed(SEED))
    for ids in (plan[0], plan[-1]):
        sample = batch(data, ids, device)
        check(sample["action"].shape == (len(ids), CHUNK, 7) and sample[STATE].shape == (len(ids), 7)
              and all(torch.isfinite(v).all() for v in sample.values()), "Invalid training batch")
    return dict(passed=True, subset=subset, reports=hashes, rows=len(data), optimizer_steps=0,
                batches=len(plan), batch_size=BATCH, last_batch_size=len(plan[-1]), device=device)


def config(subset, hashes, device, parent):
    here = Path(__file__).parent
    sources = [here / name for name in ("train.py", "dataset.py", "placements.py")]
    sources += [here.parent / name for name in ("train_act.py", "act_smoke.py", "cp3_dataset.py", "cp3_raw.py")]
    return dict(format=FORMAT, subset=subset, reports=hashes, parent_sha256=parent,
                batch=BATCH, seed=SEED, chunk=CHUNK, execute=EXECUTE, device=device,
                versions={key: version(key) for key in ("torch", "torchvision", "lerobot", "numpy")},
                code={path.name: digest(path) for path in sources})


def checkpoint(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    cfg, info = saved["config"], saved["info"]
    check(cfg["format"] == FORMAT and cfg["subset"] in TRAIN and info["subset"] == cfg["subset"]
          and info["training_eligible"] and info["task"] == TASK
          and info["chunk"] == cfg["chunk"] == CHUNK and cfg["execute"] == EXECUTE
          and info["fps"] == FPS and info["floor"] == 1e-6 and cfg["batch"] == BATCH
          and saved["epoch"] > 0 and saved["updates"] == saved["epoch"] * ceil(info["rows"]/BATCH)
          and "rng" in saved and "optimizer" in saved, "Invalid OreSat checkpoint")
    return saved


def load_policy(path, device):
    saved = checkpoint(path)
    policy = build_policy(device)
    policy.load_state_dict(saved["model"], strict=True)
    policy.eval()
    policy.reset()
    policy.cp4_run = dict(saved["config"], epoch=saved["epoch"], updates=saved["updates"])
    return policy, saved["info"]


def apply_stats(data, stats):
    """Use the parent's normalization in both branches, including at inference."""
    check(set(stats) == {STATE, "action"}, "Unknown normalization features")
    for key, values in stats.items():
        mean = torch.tensor(values["mean"], dtype=torch.float32)
        std = torch.tensor(values["std"], dtype=torch.float32)
        check(mean.shape == std.shape == (7,) and torch.isfinite(mean).all()
              and torch.isfinite(std).all() and (std >= 0).all(), "Invalid parent statistics")
        data.means[key] = mean
        data.scales[key] = std.clamp_min(data.info["floor"])
    data.info = dict(data.info, stats=stats)


def train(root, subset, run, epochs, *, device, parent=None, resume=False):
    check(epochs > 0 and not (resume and parent), "Use --parent for a new run or --resume to continue")
    data, hashes = verified_data(root, subset)
    generator = _seed(device)
    latest = run / "latest.pt"
    cfg_path = run / "config.json"
    if resume:
        saved = checkpoint(latest)
        cfg = config(subset, hashes, device, saved["config"]["parent_sha256"])
        check(cfg == saved["config"] == read_json(cfg_path), "Resume configuration mismatch")
    else:
        check(not run.exists() or not any(run.iterdir()), "Use a new run directory")
        cfg = config(subset, hashes, device, digest(parent) if parent else None)
        saved = checkpoint(parent) if parent else None
        if saved:
            check(saved["info"]["split_sha256"] == data.info["split_sha256"]
                  and saved["config"]["device"] == device, "Incompatible parent")
    policy = build_policy(device)
    preset = policy.config.get_optimizer_preset()
    optimizer = preset.build(policy.get_optim_params())
    completed = 0
    if saved:
        apply_stats(data, saved["info"]["stats"])
        if resume:
            completed = saved["epoch"]
            check(saved["info"] == data.info and epochs > completed, "Wrong data or target epoch")
        policy.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        _restore_rng(saved["rng"], generator)
        del saved
    if not resume:
        write_json(cfg_path, cfg)
    for epoch in range(completed+1, epochs+1):
        policy.train()
        plan = batches(len(data), generator)
        loss = 0.
        for ids in plan:
            terms = _update(policy, optimizer, batch(data, ids, device), preset.grad_clip_norm)
            loss += terms["loss"] * len(ids)
        report = dict(epoch=epoch, updates=epoch*len(plan), mean_loss=loss/len(data),
                      rows=len(data), last_batch_size=len(plan[-1]))
        state = dict(config=cfg, info=data.info, epoch=epoch, updates=report["updates"],
                     model=policy.state_dict(), optimizer=optimizer.state_dict(),
                     rng=_rng_state(generator, device))
        if epoch % 5 == 0 or epoch == epochs:
            _save(run / f"epoch_{epoch:03d}.pt", state)
        _save(latest, state)
        write_json(run / f"epoch_{epoch:03d}.json", report)
        print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("subset", choices=list(TRAIN))
    parser.add_argument("--run", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--parent", type=Path)
    args = parser.parse_args()
    if args.check_only:
        torch.set_num_threads(1)
        print(json.dumps(check_only(args.root, args.subset, args.device), indent=2))
    elif args.run is None or args.epochs is None:
        parser.error("--run and --epochs are required for actual training")
    else:
        train(args.root, args.subset, args.run, args.epochs, device=args.device,
              parent=args.parent, resume=args.resume)


if __name__ == "__main__":
    main()
