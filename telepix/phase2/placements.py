"""Fixed disjoint solar PCB placement banks. Only the train bank feeds collection."""

import json
from pathlib import Path

import numpy as np

from ..cp3_raw import check, digest, write_json
from .bench import OFFSETS

ROOT = Path("outputs/phase2/cp3/v1")
RESULTS = Path("results/phase2/cp3")
SEED = 2026121803
MIN_UM = 500
# First 10 include the near-centre pilot and cover corners and edges.
FIRST = (12, 0, 24, 4, 20, 2, 22, 10, 14, 18)
COUNTS = {"pilot1": 1, "train10": 10, "train50": 50}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def freeze(path, value):
    if path.exists():
        check(read(path) == value, f"Refusing to change {path}")
    else:
        write_json(path, value)


def generate():
    used = [(int(x*1000), int(y*1000)) for x, y in OFFSETS]
    rng = np.random.default_rng(SEED)

    def sample(split, cell, rank):
        for _ in range(2000):
            x, y = rng.integers(0, 4000, 2) + np.array([cell % 5, cell // 5]) * 4000 - 10000
            if split == "train" and cell == 12 and rank == 0:
                x, y = 600, -600
            pair = int(x), int(y)
            if all((a-pair[0])**2 + (b-pair[1])**2 >= MIN_UM**2 for a, b in used):
                used.append(pair)
                return dict(placement_id=f"{split}_{cell:02d}_{rank:02d}", split=split,
                            cell=cell, rank=rank, xy_um=list(pair))
        raise RuntimeError("Insufficient separation")

    cells = list(FIRST) + [i for i in range(25) if i not in FIRST]
    return dict(train=[sample("train", i, j) for j in range(2) for i in cells],
                val=[sample("val", i, 0) for i in range(25) if i % 5 != i // 5],
                test=[sample("test", i, j) for i in range(25) for j in range(4)],
                reserve=[sample("reserve", i, 0) for i in range(25)])


def prepare(root):
    directory = root / "splits"
    banks = generate()
    hashes = {}
    for name, rows in banks.items():
        path = directory / (name + ".json")
        freeze(path, rows)
        hashes[name] = digest(path)
    freeze(directory / "manifest.json", dict(seed=SEED, min_um=MIN_UM, files=hashes,
                                              counts={k: len(v) for k, v in banks.items()}))


def load(root, split="train"):
    check(split in ("train", "val", "reserve"), "No test access from CP3")
    directory = root / "splits"
    path = directory / (split + ".json")
    manifest = read(directory / "manifest.json")
    check(manifest["seed"] == SEED and digest(path) == manifest["files"][split], "Changed placements")
    return read(path)
