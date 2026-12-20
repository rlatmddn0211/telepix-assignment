"""Reconstruct a fresh episode by command replay, never by moving the part."""

import numpy as np

from ..cp3_raw import check, digest
from .recorder import capture, create, load, signature, verify
from .bench import SOLAR
from .recovery import correction
from ..control import STEPS


def _at(sim, trace, i):
    check(sim.ms == trace["ms"][i], "Replay clock drift")
    check(signature(sim.data) == trace["signature"][i], f"Integration mismatch at {sim.ms}")
    for field, value, tol in (("qpos", sim.data.qpos, 1e-8), ("qvel", sim.data.qvel, 1e-7),
                              ("velocity", sim.limiter.velocity, 1e-10),
                              ("prev_target", sim.limiter.applied, 1e-10),
                              ("state", sim.observe(), 1e-10)):
        check(np.max(abs(value - trace[field][i])) <= tol, f"{field} diverged at {sim.ms}")


def _prefix(sim, trace, n):
    _at(sim, trace, 0)
    for i in range(n):
        goal = sim.advance(trace["request"][i])
        check(goal is not None and np.array_equal(goal, trace["action"][i]), "Changed limiter")
        _at(sim, trace, i+1)
    samples = np.asarray(sim.telemetry)
    check(np.array_equal(samples, trace["telemetry"][:len(samples)], equal_nan=True),
          "Physics telemetry disagrees")


def restore(root, parent, ms):
    """New limiter, event counters, state and clock from the actual request prefix."""
    r, t = load(root / "raw" / parent)
    check(r["parent_id"] is None and r["id"] == parent and not r["success"], "Expected failure")
    check(ms in t["query_ms"] and ms < r["elapsed_ms"] and ms % STEPS == 0,
          "Not a live policy observation")
    sim = create(r)
    n = int(ms // STEPS)
    _prefix(sim, t, n)
    check(not sim.done and sim.ms == ms, "Terminal handover")
    return sim


def replay(root, eid, learned=None):
    """Check exact native replay or run inverse-normalized actions through the same plant."""
    raw = root / "raw"
    r, t = load(raw / eid)
    check(r["id"] == eid, "Episode ID mismatch")
    if r["parent_id"]:
        parent = raw / r["parent_id"]
        check(r["parent_sha256"] == digest(parent / "audit.json"), "Parent changed")
        sim = restore(root, r["parent_id"], r["branch_ms"])
        sim.telemetry.clear()
    else:
        sim = create(r)
    _at(sim, t, 0)
    if learned is None:
        _prefix(sim, t, len(t["request"]))
        if r.get("invalid"):
            # No physical time elapses on a refused command.
            check(sim.ms == r["invalid"]["ms"], "Invalid stop clock")
            sim.invalid = r["invalid"]
    else:
        start = r["warmup_steps"]
        expected = t["action"][start:]
        check(r["success"] and learned.dtype == np.float32 and expected.shape == learned.shape,
              "Wrong readback length or dtype")
        np.testing.assert_allclose(learned, expected, rtol=0, atol=5e-7)
        for action in np.vstack((t["request"][:start], learned)):
            if sim.done:
                break
            sim.advance(action)
    result = sim.finish()
    if learned is None:
        for name in ("failure", "success", "elapsed_ms", "events_ms", "limiter", "max_verify_error_mm"):
            check(r[name] == result[name], f"Replay failed for {eid} field {name}")
    else:
        check(result["success"] and sim.ms == r["elapsed_ms"] and
              result["limiter"]["limited"] == 0, f"Readback failed {eid}: {result}")
    return result


def fork(root, parent, eid, branch_ms, kind):
    """Guard intervention eligibility and retain the original failed episode unchanged."""
    folder = root / "raw" / parent
    original = verify(folder)
    check(original["split"] in ("dev", "train") and original["rail_mm"] == -3
          and original["case"]["grip"] == SOLAR.grip
          and original["failure"] not in ("unstable", "control_failed"), "Ineligible source")
    check(original["kind"] in ("control", "policy") and original["id"] == parent, "Wrong source")
    replay(root, parent)
    sim = restore(root, parent, branch_ms)
    events = sim.judge.events_ms
    if kind == "pregrasp":
        with np.load(folder / "trace.npz", allow_pickle=False) as t:
            closed = np.any(t["action"][:branch_ms // STEPS, 6] > 1e-8)
        check(not closed and not {"touch", "grasp", "liftoff"}.intersection(events),
              "Past first closure or contact")
    else:
        check(kind == "held" and "hold" in events and not {"seat", "release"}.intersection(events),
              "Requires continuous loaded grasp before seating")
    meta = {k: original[k] for k in ("split", "placement_id", "xy_um", "case", "rail_mm", "error_mm",
                                      "fps", "physics_hz", "mujoco", "seed", "files_version", "limit_ms")}
    meta.update(id=eid, kind="correction", warmup_steps=0, branch_ms=branch_ms, branch_kind=kind,
                parent_id=parent, parent_sha256=digest(folder / "audit.json"))
    dest = root / "raw" / eid
    if dest.exists():
        result = verify(dest)
        check(all(result[k] == v for k, v in meta.items()), "Stale correction")
        return result
    plan = correction(sim.model, sim.data, sim.limiter.applied, sim.limiter.velocity, kind)
    return capture(dest, meta, sim, plan)
