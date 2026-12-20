"""Deterministic recovery slots for the exploratory 100k CP6 fine-tune."""
import numpy as np


def _pools(anchors):
    originals, centers, pairs = [], [], {}
    seen_sources, seen_queries = set(), set()
    for row in sorted(anchors, key=lambda a: a["source_index"]):
        i, name, role = row["source_index"], row["id"], row["variant"]
        query = (name, row["index"])
        if i < 0 or i in seen_sources or query in seen_queries:
            raise ValueError("Invalid or duplicate recovery source or query")
        seen_sources.add(i)
        seen_queries.add(query)
        if not name.startswith("A2_train_"):
            raise ValueError("CP6 recovery requires A-v2 train anchors")
        if role in ("original", "center") and name.endswith("_" + role):
            (originals if role == "original" else centers).append(i)
        elif role in ("minus", "plus") and "_" + role + "_" in name:
            placement, radius = name.rsplit("_" + role + "_", 1)
            key = (placement, radius, row["index"], row["stage"])
            pairs.setdefault(key, {})[role] = i
        else:
            raise ValueError("Unexpected recovery variant")
    if not originals or not centers or not pairs or any(len(p) != 2 for p in pairs.values()):
        raise ValueError("Missing recovery pool or unmatched signed query")
    return originals, centers, [(p["minus"], p["plus"]) for p in pairs.values()]


def build_plan(anchors, seed=20261219):
    """Map 100k batches of 16 to DiagnosticACT source indices, or -1 for base data.

    At 5% recovery, shuffle full pools before reusing any query. This avoids
    disproportionately repeating small stages under CP5 proposal weights.
    Each signed pair travels together through the shuffle and into one block.
    """
    originals, centers, pairs = _pools(anchors)
    rng = np.random.default_rng(seed)

    def draw(pool, count):
        pool = np.asarray(pool, dtype=np.int64)
        passes = (count + len(pool) - 1) // len(pool)
        return np.concatenate([rng.permutation(pool) for _ in range(passes)])[:count]

    blocks = 20_000
    use_center = np.arange(blocks) % 10 == 9
    samples = np.empty((blocks, 4), dtype=np.int64)
    samples[:, :2] = draw(originals, blocks * 2).reshape(-1, 2)
    samples[use_center, 2:] = draw(centers, use_center.sum() * 2).reshape(-1, 2)
    samples[~use_center, 2:] = draw(pairs, (~use_center).sum())

    # Place four recovery queries into distinct batches of each five-batch block.
    plan = np.full((blocks, 5, 16), -1, dtype=np.int64)
    batches = rng.random((blocks, 5)).argsort(axis=1)[:, :4]
    slots = rng.integers(16, size=batches.shape)
    plan[np.arange(blocks)[:, None], batches, slots] = samples
    return plan.reshape(-1, 16)
