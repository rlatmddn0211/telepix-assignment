"""Freeze a simulation-only A-v2 experiment without altering CP5 approval records."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from ..cp3_raw import check, digest
from . import cp5_a_dataset as source
from .cp5_branches import records
from .cp5_export import MODEL
from .cp5_sources import CHECKPOINT, NORMALS, TRAIN
from .cp6_mix import build_plan
from .placements import freeze, read
from .train import BATCH, CHUNK, checkpoint

JOB = Path("outputs/phase2/cp6/dual100k")
ROOT = source.ROOT
START, STEPS = 200_000, 100_000
QUOTAS = dict(original=40000, minus=18000, plus=18000, center=4000)


def verify_sources():
    """Recheck hashes, metadata, all images and actions in the full source index."""
    check(digest(MODEL) == CHECKPOINT, "Changed CP4 checkpoint")
    info = checkpoint(MODEL)["info"]
    JOB.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=JOB) as tmp:
        path = Path(tmp) / "index"
        source.build_index(ROOT, path, info)
        for name in ("manifest.json", "anchors.jsonl"):
            check(digest(path/name) == digest(ROOT/"dataset"/name), "Changed " + name)
        report = source.verify(source.DiagnosticACT(ROOT, path))
        freeze(JOB/"verified.json", dict(report, manifest=digest(path/"manifest.json"),
                                         checkpoint=CHECKPOINT))


def matched_data(info):
    quality = read(ROOT/"quality.json")
    verified = read(JOB/"verified.json")
    report = read(ROOT/"dataset/verification.json")
    check(all(digest(ROOT/f) == h for f, h in quality["evidence"].items())
          and quality["approved"] == 0 and not quality["cp6_ready"]
          and verified["manifest"] == report["manifest_sha256"] == digest(ROOT/"dataset/manifest.json")
          and verified["checkpoint"] == CHECKPOINT and report["passed"]
          and all(verified[k] == report[k] for k in verified.keys() - {"manifest", "checkpoint"}),
          "CP5 source evidence mismatch")
    data = source.DiagnosticACT(ROOT, ROOT/"dataset")
    view = read(ROOT/"matched/manifest.json")
    anchors = records(ROOT/"matched/anchors.jsonl")
    check(data.info["stats"] == info["stats"] and data.info["floor"] == info["floor"]
          and data.info["split_sha256"] == info["split_sha256"] == TRAIN
          and view["source_anchors_sha256"] == data.info["anchors_sha256"]
          and view["anchors_sha256"] == digest(ROOT/"matched/anchors.jsonl")
          and len(anchors) == view["rows"] == 1632 and view["groups"] == 99,
          "Unexpected matched cohort")
    train = {e["placement_id"] for e in info["episodes"] if e["split"] == "train"}
    names = set()
    for row in anchors:
        a = data.anchors[row["source_index"]]
        e = data.episodes[a["id"]]
        check(all(row[k] == a[k] for k in ("id", "index", "stage", "variant"))
              and a["valid"] == CHUNK and e["placement_id"] == a["placement_id"] in train
              and e["split"] == ("train" if a["variant"] == "original" else "dev"),
              "Unexpected recovery source")
        names.add(a["id"])
    check(len(names) == view["episodes"] == 264, "Changed matched episodes")
    return data, anchors


def normal_plan(rows, shuffle):
    """Reproduce CP4 randperm epochs, including the final partial epoch."""
    check(rows == 13200 and rows % BATCH == 0, "Unexpected train50 size")
    g = torch.Generator().set_state(shuffle)
    states, orders = [g.get_state()], []
    for _ in range(0, STEPS, rows // BATCH):
        orders.append(torch.randperm(rows, generator=g).numpy())
        states.append(g.get_state())
    return np.concatenate(orders).reshape(-1, BATCH)[:STEPS], states


def mix(plan, anchors, data, info):
    """Replace only full-length queries so paired batches have identical padding."""
    slots = build_plan(anchors)
    idx, col = np.where(slots >= 0)
    selected = slots[idx, col]
    counts = Counter(data.anchors[i]["variant"] for i in selected)
    check(counts == QUOTAS and len(set(idx)) == len(idx)
          and len(set(selected)) == len(anchors), "Recovery schedule mismatch")
    valid = np.concatenate([np.arange(e["length"]) + CHUNK <= e["length"] for e in info["episodes"]])
    # Search forward within the same batch if the random replacement was padded.
    options = (col[:, None] + np.arange(BATCH)) % BATCH
    full = valid[plan[idx[:, None], options]]
    check(full.any(axis=1).all(), "No full query in paired batch")
    col = options[np.arange(len(idx)), full.argmax(axis=1)]
    mixed = plan.copy()
    mixed[idx, col] = len(valid) + selected
    return mixed


def settings(arm, plan, original):
    paths = ("cp6_train.py", "cp6_data.py", "cp6_mix.py", "cp5_a_dataset.py", "cp5_export.py")
    return dict(format="oresat-act-cp6-v1", arm=arm, experimental=True, cp5_approved=False,
                parent_sha256=CHECKPOINT, start=START, steps=STEPS, batch=BATCH,
                normal=STEPS*BATCH-(sum(QUOTAS.values()) if arm == "recovery" else 0),
                recovery=QUOTAS if arm == "recovery" else {}, chunk=CHUNK, execute=4,
                lr=1e-5, device="cuda", seed_mix=20261219,
                cp4=original, quality_sha256=digest(ROOT/"quality.json"),
                verified_sha256=digest(JOB/"verified.json"),
                schedule_sha256=sha256(plan.tobytes()).hexdigest(),
                code={k: digest(Path(__file__).with_name(k)) for k in paths})


if __name__ == "__main__":
    torch.set_num_threads(1)
    verify_sources()
    print("Verified full A-v2 index and frozen CP4 checkpoint")
