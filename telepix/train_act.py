"""Train the CP4 ACT policy on a fixed CP3 training subset. Resume at epoch boundaries."""

import argparse
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import random
import tempfile
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import default_collate

from .act_smoke import CAMERAS, CHUNK, EXECUTE, SEED, STATE
from .cp3_raw import check, digest, write_json

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs/cp3/v1"
REFERENCE = ROOT / "results/cp3"
EPOCHS = {"train10": 10, "train100": 20}
BATCH = 16


def _metadata(subset):
    check(subset in EPOCHS, "Training requires train10 or train100")
    path = REFERENCE / f"{subset}_readback.json"
    report = json.loads(path.read_text())
    info = json.loads((REFERENCE / f"{subset}_meta.json").read_text())
    episodes = info["episodes"]
    n = int(subset[5:])
    check(report["passed"] and report["episodes"] == len(episodes) == n, "Wrong subset size")
    check(report["rows"] == info["rows"] == 272*n and info["chunk"] == CHUNK
          and info["fps"] == 20, "Invalid CP3 dimensions")
    ids = [e["id"] for e in episodes]
    check(len(set(ids)) == n and all(i.startswith("train_") for i in ids), "Invalid training IDs")
    return info, digest(path), report["files"]


def verified_data(subset):
    """Check the local dataset against the accepted CP3 metadata and all recorded hashes."""
    info, fingerprint, files = _metadata(subset)
    path = DATA / subset
    check(not path.is_symlink() and path.is_dir(), "Missing training dataset or unexpected link")
    actual = {}
    for f in sorted(path.rglob("*")):
        check(not f.is_symlink(), "Unexpected link in dataset")
        if f.is_file():
            actual[str(f.relative_to(path))] = digest(f)
    check(actual == files, "Training file set or SHA256 differs from CP3")
    check(json.loads((path / "cp3.json").read_text()) == info, "Episode metadata or statistics mismatch")
    return path, info, fingerprint


def _config(subset, fingerprint, history, smoke_batches, device):
    modules = ("train_act", "act_smoke", "cp3_dataset", "cp4_policy", "cp3_raw")
    return dict(subset=subset, data_sha256=fingerprint, history=history, smoke_batches=smoke_batches,
                batch=BATCH, seed=SEED, chunk=CHUNK, execute=EXECUTE, cameras=list(CAMERAS),
                tf32=False, amp=False, device=device, workers=0,
                optimizer="AdamW", lr=1e-5, weight_decay=1e-4, grad_clip=10.,
                versions={n: version(n) for n in ("lerobot", "torch", "torchvision", "numpy", "mujoco")},
                gpu=torch.cuda.get_device_name() if device == "cuda" else None,
                code={n: digest(Path(__file__).with_name(n+".py")) for n in modules})


def _seed(device):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    return torch.Generator().manual_seed(SEED)


def _rng_state(generator, device):
    # Keep the checkpoint compatible with torch.load(weights_only=True).
    name, keys, pos, has_gauss, cached = np.random.get_state()
    return dict(python=random.getstate(), numpy=(name, keys.tolist(), pos, has_gauss, cached),
                torch=torch.get_rng_state(), shuffle=generator.get_state(),
                cuda=torch.cuda.get_rng_state_all() if device == "cuda" else [])


def _restore_rng(state, generator):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    generator.set_state(state["shuffle"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def _save(path, obj):
    """The previous checkpoint stays usable if training stops during serialization."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        torch.save(obj, temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _checkpoint(path, expected=None):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    cfg = saved["config"]
    if expected is not None:
        check(cfg == expected, "Settings, data or code changed. Start a new training run.")
    info, fingerprint, _ = _metadata(cfg["subset"])
    check(cfg["data_sha256"] == fingerprint and saved["info"] == info, "Wrong CP3 training data")
    batches = cfg["smoke_batches"] or info["rows"] // BATCH
    check(cfg["batch"] == BATCH and 0 < batches <= info["rows"] // BATCH
          and saved["epoch"] > 0 and saved["updates"] == saved["epoch"] * batches,
          "Inconsistent epoch or update count")
    return saved


def load_policy(path, device):
    """Return a reset inference policy and the matching CP3 normalization metadata."""
    from .cp4_policy import build_policy

    saved = _checkpoint(path)
    policy = build_policy(device, history=saved["config"]["history"])
    policy.load_state_dict(saved["model"], strict=True)
    policy.eval()
    policy.reset()
    policy.cp4_run = dict(saved["config"], epoch=saved["epoch"], updates=saved["updates"])
    return policy, saved["info"]


def _update(policy, optimizer, batch, clip):
    optimizer.zero_grad(set_to_none=True)
    loss, terms = policy(batch)
    if not torch.isfinite(loss) or not all(math.isfinite(v) for v in terms.values()):
        raise FloatingPointError("Non-finite loss")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), clip, error_if_nonfinite=True)
    optimizer.step()
    return dict(loss=loss.item(), **terms, gradient_norm=norm.item())


def _model_sha256(policy):
    h = hashlib.sha256()
    for key, tensor in policy.state_dict().items():
        h.update(key.encode())
        h.update(tensor.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


@torch.inference_mode()
def diagnostics(policy, base, data, device):
    """Label by the target frame after inference. All anchors belong to train10."""
    import mujoco as mj
    from .robot import load_model

    model = load_model()
    scratch = mj.MjData(model)

    def tcp(action):
        scratch.qpos[:6] = action[:6]
        mj.mj_fwdPosition(model, scratch)
        return scratch.site("tcp").xpos.copy()

    # CP3 rows start after the 6 home commands. Compare the same target at three horizons.
    anchors = {"grasp": 78, "hold": 112, "insert": 200, "release": 229}
    policy.eval()
    rows = {}
    for label, target in anchors.items():
        rows[label] = {}
        for h in (1, 4, 20):
            batch = default_collate([data[e["start"] + target-h+1] for e in base.info["episodes"][:10]])
            check(not batch["action_is_pad"][:, h-1].any(), "Invalid diagnostic anchor")
            obs = {k: batch[k].to(device) for k in (*CAMERAS, STATE)}
            chunk = policy.predict_action_chunk(obs)
            predictions = base.denormalize_action(chunk[:, h-1].cpu()).numpy()
            targets = base.denormalize_action(batch["action"][:, h-1]).numpy()
            err = abs(predictions-targets).mean(axis=0)
            delta = np.array([tcp(p)-tcp(t) for p, t in zip(predictions, targets, strict=True)])*1000
            rows[label][str(h)] = dict(joint_mae_rad=err[:6].tolist(), closure_mae=float(err[6]),
                                       tcp_xy_mm=float(np.linalg.norm(delta[:, :2], axis=1).mean()),
                                       tcp_z_mm=float(abs(delta[:, 2]).mean()))
    policy.train()
    return rows


def _epoch(run, epoch, policy, optimizer, generator, base, data, config):
    device = config["device"]
    size = config["smoke_batches"] or len(data) // BATCH
    indices = torch.randperm(len(data), generator=generator).view(-1, BATCH)[:size]
    policy.train()
    records, window = [], []
    start = perf_counter()
    for i, ids in enumerate(indices.tolist(), 1):
        step = (epoch-1)*size+i
        try:
            batch = {k: x.to(device) for k, x in default_collate([data[j] for j in ids]).items()}
            metrics = _update(policy, optimizer, batch, config["grad_clip"])
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            write_json(run / "failure.json", dict(epoch=epoch, step=step, indices=ids, error=str(exc)))
            raise
        if i == 1:
            first = dict(indices=ids, **metrics)
            if config["smoke_batches"]:
                first["model_sha256"] = _model_sha256(policy)
        window.append(metrics)
        if i % 50 == 0 or i == size:
            elapsed = perf_counter()-start
            row = {key: float(np.mean([m[key] for m in window])) for key in metrics}
            row.update(epoch=epoch, step=step, batches=len(window), seconds=elapsed,
                       rows_per_second=len(window)*BATCH/elapsed,
                       lr=[g["lr"] for g in optimizer.param_groups],
                       peak_cuda_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else 0)
            records.append(row)
            print(json.dumps(row, allow_nan=False), flush=True)
            window.clear()
            start = perf_counter()
    return dict(epoch=epoch, updates=epoch*size, first_update=first, intervals=records,
                diagnostics=diagnostics(policy, base, data, device))


def train(subset, run, epochs, *, device, resume=False, smoke_batches=0, history=False):
    from .cp3_dataset import ACTDataset
    from .cp4_policy import HistoryDataset, build_policy

    generator = _seed(device)
    path, info, fingerprint = verified_data(subset)
    check(epochs >= 1 and 0 <= smoke_batches < info["rows"]//BATCH, "Invalid training budget")
    cfg = _config(subset, fingerprint, history, smoke_batches, device)
    latest = run / "latest.pt"
    if resume:
        check(json.loads((run / "config.json").read_text()) == cfg, "Resume configuration mismatch")
    else:
        check(not run.exists() or not any(run.iterdir()), "Run already exists. Use --resume or a new path.")
        write_json(run / "config.json", cfg)
    base = ACTDataset(path)
    data = HistoryDataset(base) if history else base
    policy = build_policy(device, history=history)
    preset = policy.config.get_optimizer_preset()
    optimizer = preset.build(policy.get_optim_params())
    check(isinstance(optimizer, torch.optim.AdamW) and len(optimizer.param_groups) == 2
          and preset.grad_clip_norm == cfg["grad_clip"]
          and all(g["lr"] == cfg["lr"] and g["weight_decay"] == cfg["weight_decay"]
                  and g["betas"] == (0.9, 0.999) and g["eps"] == 1e-8
                  for g in optimizer.param_groups), "Unexpected ACT optimizer preset")
    completed = 0
    if resume:
        saved = _checkpoint(latest, cfg)
        completed = saved["epoch"]
        check(epochs > completed, "Specify a target epoch greater than the completed epoch")
        policy.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        _restore_rng(saved["rng"], generator)
        del saved
    for epoch in range(completed+1, epochs+1):
        before = _model_sha256(policy) if smoke_batches else None
        report = _epoch(run, epoch, policy, optimizer, generator, base, data, cfg)
        if smoke_batches:
            report.update(before_sha256=before, after_sha256=_model_sha256(policy))
            check(before != report["after_sha256"], "No parameter update")
        saved = dict(model=policy.state_dict(), config=cfg, info=info,
                     epoch=epoch, updates=report["updates"])
        write_json(run / f"epoch_{epoch:03d}.json", report)
        if epoch % 5 == 0 or smoke_batches:
            _save(run / f"epoch_{epoch:03d}.pt", saved)
        _save(latest, dict(saved, optimizer=optimizer.state_dict(), rng=_rng_state(generator, device)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("subset", choices=EPOCHS)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--epochs", type=int, help="Total target epoch including completed epochs")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--history", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--smoke-batches", type=int, default=0,
                        help="Use a short verification-only run, ineligible for model selection")
    args = parser.parse_args()
    train(args.subset, args.run, EPOCHS[args.subset] if args.epochs is None else args.epochs,
          device=args.device, resume=args.resume, smoke_batches=args.smoke_batches, history=args.history)


if __name__ == "__main__":
    main()
