"""Sample native MuJoCo poses for Phase 2 video, without interpolating contacts."""

from collections.abc import Iterable
from operator import index
from pathlib import Path

import numpy as np

from telepix.cp3_raw import check, digest
from telepix.phase2.recorder import create, load
from telepix.phase2.replay import _prefix


def sample(folder: Path, times: Iterable[int]) -> dict[int, np.ndarray]:
    """Replay one record and return independent qpos copies at absolute millisecond ticks."""
    folder = Path(folder)
    record, trace = load(folder)
    check(record["id"] == folder.name, "Episode ID mismatch")
    requested = {index(t) for t in times}
    check(all(0 <= t <= record["elapsed_ms"] for t in requested), "Tick outside episode")
    parent = None
    if record["parent_id"]:
        source = folder.parent / record["parent_id"]
        check(digest(source / "audit.json") == record["parent_sha256"], "Parent changed")
        parent, prefix = load(source)
        check(parent["id"] == source.name and not parent["parent_id"], "Invalid parent")
    sim = create(parent or record)
    poses = {}

    def snapshot():
        if sim.ms in requested:
            poses[sim.ms] = sim.data.qpos.copy()

    class Recorder(list):
        # Simulation emits telemetry exactly once per completed 1 ms physics step.
        def append(self, row):
            super().append(row)
            snapshot()

    snapshot()
    sim.telemetry = Recorder()
    if parent:
        branch = record["branch_ms"]
        i = int(np.searchsorted(prefix["ms"], branch))
        check(i < len(prefix["ms"]) and prefix["ms"][i] == branch, "Invalid branch time")
        _prefix(sim, prefix, i)
        sim.telemetry.clear()
    # The shared replay path checks integration hashes, applied targets, controller
    # history and the complete 1 kHz telemetry, including a partial terminal step.
    _prefix(sim, trace, len(trace["request"]))
    check(len(sim.telemetry) == len(trace["telemetry"]), "Telemetry length changed")
    sim.telemetry = None  # Release the local callback before rendering further episodes.
    if record.get("invalid"):
        check(record["invalid"]["ms"] == sim.ms, "Invalid stop clock")
        sim.invalid = record["invalid"]
    for key, value in sim.finish().items():
        check(value == record[key], f"{record['id']} replay mismatch in {key}")
    check(poses.keys() == requested, "Missing sampled tick")
    return poses
