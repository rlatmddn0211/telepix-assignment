"""Verify one CP3 batch with the official LeRobot ACT policy, without optimizer steps."""

import argparse
from importlib.metadata import version
from itertools import accumulate
import json
import math
from pathlib import Path

import torch
from torch.utils.data import default_collate

CAMERAS = ("observation.images.external", "observation.images.wrist")
STATE = "observation.state"
CHUNK = 20
EXECUTE = 4
SEED = 20261218


def probe_batch(dataset):
    """Include grasp, insertion and both sides of an episode boundary when present."""
    lengths = [int(n) for n in dataset.lengths]
    if not lengths or min(lengths) < CHUNK or sum(lengths) != len(dataset):
        raise ValueError("Invalid episode lengths")
    ends = list(accumulate(lengths))
    n = ends[0]
    # The anchors 78 and 200 correspond to the first CP2 grasp and insertion.
    indices = [0, min(78, n-1), min(200, n-1), n-CHUNK, n-CHUNK+1, n-1]
    if len(lengths) > 1:
        indices.extend((n, len(dataset)-1))
    indices = list(dict.fromkeys(indices))
    shapes = {key: (3, 240, 320) for key in CAMERAS}
    shapes.update({STATE: (7,), "action": (CHUNK, 7), "action_is_pad": (CHUNK,)})
    samples = []
    for i in indices:
        row = dataset[i]
        if set(row) != set(shapes):
            raise ValueError(f"Unexpected or missing keys at {i}: {set(row) ^ set(shapes)}")
        for key, shape in shapes.items():
            dtype = torch.bool if key == "action_is_pad" else torch.float32
            x = row[key]
            if x.shape != shape or x.dtype != dtype or not torch.isfinite(x).all():
                raise ValueError(f"Invalid {key} at {i}")
            if key in CAMERAS and (x.min() < 0 or x.max() > 1):
                raise ValueError(f"{key} must use [0,1] RGB")
        remaining = next(end for end in ends if end > i) - i
        mask = torch.arange(CHUNK) >= remaining
        if not torch.equal(row["action_is_pad"], mask):
            raise ValueError(f"Action mask crossed an episode boundary at {i}")
        if mask.any() and not (row["action"][mask] == row["action"][remaining-1]).all():
            raise ValueError(f"Padding is not the last valid target at {i}")
        samples.append(row)
    return indices, default_collate(samples)


def build_policy(device, *, state_dim=7):
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy

    inputs = {c: PolicyFeature(FeatureType.VISUAL, (3, 240, 320)) for c in CAMERAS}
    inputs[STATE] = PolicyFeature(FeatureType.STATE, (state_dim,))
    config = ACTConfig(
        input_features=inputs, output_features={"action": PolicyFeature(FeatureType.ACTION, (7,))},
        n_obs_steps=1, chunk_size=CHUNK, n_action_steps=EXECUTE, use_vae=True,
        device=device, push_to_hub=False, pretrained_backbone_weights=None,
    )
    return ACTPolicy(config).to(device)


def smoke(dataset, device):
    """Check gradient flow, masked targets, observation-only inference and queue reset."""
    torch.manual_seed(SEED)
    indices, samples = probe_batch(dataset)
    policy = build_policy(device)
    batch = {k: v.to(device) for k, v in samples.items()}
    for key in (*CAMERAS, STATE, "action"):
        batch[key].requires_grad_(True)
    policy.train()
    loss, terms = policy(batch)
    if not torch.isfinite(loss) or not all(math.isfinite(v) for v in terms.values()):
        raise ValueError("Non-finite ACT loss")
    loss.backward()
    grads = [p.grad for p in policy.parameters() if p.grad is not None]
    norm = torch.stack([g.norm() for g in grads]).norm().item()
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError("Missing or non-finite parameter gradients")
    input_norms = {}
    for key in (*CAMERAS, STATE, "action"):
        g = batch[key].grad
        if g is None or not torch.isfinite(g).all() or g.norm() <= 0:
            raise ValueError(f"Invalid gradient for {key}")
        input_norms[key] = g.norm().item()
    padded_gradients = batch["action"].grad[batch["action_is_pad"]].count_nonzero().item()
    if padded_gradients:
        raise ValueError("Padded actions influenced the loss")
    policy.zero_grad(set_to_none=True)
    policy.eval()
    with torch.no_grad():
        obs = {k: batch[k][:1] for k in (*CAMERAS, STATE)}
        chunk = policy.predict_action_chunk(obs)
        if chunk.shape != (1, CHUNK, 7) or not torch.isfinite(chunk).all():
            raise ValueError("Invalid ACT prediction")
        # Leave three actions pending, then simulate reset before the next episode.
        policy.select_action(obs)
        policy.reset()
        queued = torch.stack([policy.select_action(obs) for _ in range(EXECUTE)], dim=1)
        torch.testing.assert_close(queued, chunk[:, :EXECUTE])
        policy.reset()
        physical = dataset.denormalize_action(chunk.cpu())
        if physical.shape != chunk.shape or not torch.isfinite(physical).all():
            raise ValueError("Invalid inverse action transform")
    return {
        "passed": True, "episodes": len(dataset.lengths), "rows": len(dataset),
        "seed": SEED, "device": device, "torch": torch.__version__,
        "torchvision": version("torchvision"), "lerobot": version("lerobot"),
        "policy": type(policy).__name__, "backbone": policy.config.vision_backbone,
        "pretrained": False, "use_vae": policy.config.use_vae,
        "parameters": sum(p.numel() for p in policy.parameters()), "optimizer_steps": 0,
        "indices": indices, "shapes": {k: list(v.shape) for k, v in batch.items()},
        "pad_counts": samples["action_is_pad"].sum(dim=1).tolist(),
        "loss": loss.item(), **terms, "parameter_gradient_norm": norm,
        "input_gradient_norms": input_norms, "nonzero_padded_gradients": padded_gradients,
        "inference_keys": list(obs), "chunk_shape": list(physical.shape),
        "actions_after_reset": int(queued.shape[1]),
    }


def main():
    from .cp3_dataset import ACTDataset

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"),
                        default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    report = smoke(ACTDataset(args.path), args.device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    output = json.dumps(report, indent=2, allow_nan=False) + "\n"
    args.out.write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
