"""Localize deviations from measured pregrasp and transport signals, not teacher labels."""

import numpy as np

from ..cp3_raw import check
from .bench import SOLAR, TARGET
from .placements import read
from .recorder import load

HIGH = SOLAR.pickup + SOLAR.tcp_above_center + 64
BOTTOM = HIGH - 64


def _features(r, t):
    # Do not use "error_mm" from trial.json (injected target), script phases or future actions.
    ms = t["ms"][1:]
    tcp = t["tcp_m"][1:]*1000
    part = t["qpos"][1:, 14:17]*1000
    events = r["events_ms"]
    loaded = (ms >= events.get("hold", np.inf)) & (ms < events.get("seat", np.inf))
    low = (tcp[:, 2] <= HIGH+.15) & (tcp[:, 2] > BOTTOM-1)
    before = (ms < events.get("touch", np.inf)) & (ms >= 300) & low
    # Once the empty hand has retreated, its offset is not a new approach.
    down = np.minimum.accumulate(np.where(before, tcp[:,2], np.inf))
    before &= tcp[:,2] <= down + 1
    before &= np.linalg.norm(part[:, :2] - tcp[:, :2], axis=1) <= 15
    near_frame = loaded & (np.linalg.norm(tcp[:, :2]-TARGET, axis=1) <= 2.)
    return ms, tcp, part, before, loaded, near_frame


def calibrate(root):
    """Robust per-height reference envelopes from train-only demonstrations."""
    by_bin = {}
    grips, held = [], []
    for eid in read(root/"index/train50.json"):
        r, t = load(root/"raw"/eid)
        check(r["split"] == "train" and r["success"] and r["kind"] == "expert", "Wrong reference")
        ms, tcp, p, pre, carried, _ = _features(r, t)
        for z, delta in zip(tcp[pre, 2], (tcp-p)[pre, :2], strict=True):
            by_bin.setdefault(int(z//2), []).append(delta)
        held.extend((p-tcp)[carried, :2])
        grips.append(t["action"][:, 6].max())

    def stats(samples):
        median = np.median(samples, axis=0)
        limit = np.quantile(abs(np.asarray(samples)-median), .99, axis=0)
        return [median.tolist(), np.maximum(limit, .01).tolist()]

    return dict(samples=len(grips), descent={str(k): stats(v) for k,v in by_bin.items()},
                held=stats(held), closure=float(max(grips)), width_mm=2, consecutive=3)


def _onset(ms, active, count=3):
    if len(active) < count:
        return None
    windows = np.convolve(np.asarray(active, dtype=int), np.ones(count), mode="valid")
    ids = np.flatnonzero(windows == count)
    return int(ms[ids[0]]) if ids.size else None


def analyze(r, t, limits):
    events = r["events_ms"]
    end = r["elapsed_ms"]
    ms, tcp, p, before, carried, near_frame = _features(r, t)
    closure = t["action"][:,6]
    rel = tcp-p
    off = np.zeros_like(before)
    for i in np.flatnonzero(before):
        envelope = limits["descent"].get(str(int(tcp[i,2]//2)))
        if envelope:
            center, scale = envelope
            off[i] = (abs(rel[i,:2]-center) > scale).any()
    center, scale = limits["held"]
    shifted = carried & (abs(-rel[:,:2]-center) > scale).any(axis=1)
    onsets = {
        "approach_xy": _onset(ms, off),
        "excess_closure": _onset(ms, closure > limits["closure"]+1e-5),
        "closure_missing": _onset(ms, before & (tcp[:,2] < BOTTOM+.5) & (closure <= 1e-6), 12),
        "grasp_offset": _onset(ms, shifted),
        "sustained_limit": _onset(ms, np.any(t["limited"], axis=1)),
    }
    facts = {k: v for k, v in onsets.items() if v is not None}
    cause = min(facts, key=facts.get) if facts else "undetermined"
    if r["success"]:
        cause = "success"
    elif r["failure"] in ("control_failed", "jump", "unstable", "joint_limit"):
        cause = "execution_fault"
    elif r["failure"] == "collision" and "hold" in events:
        cause = "fixture_contact"
    onset = facts.get(cause)
    queries = np.asarray(t.get("query_ms", []))
    candidates = []
    close = ms[closure > 1e-8]
    stop = min(end, events.get("touch", end), int(close[0]) if len(close) else end)
    for kind, mask, signal in [
        ("pregrasp", before & (ms < stop), onsets["approach_xy"]),
        ("held", near_frame, onsets["grasp_offset"]),
    ]:
        if r["success"] or cause in ("execution_fault", "fixture_contact"):
            break
        valid = ms[mask & np.isin(ms, queries) & (ms < end)]
        if not len(valid):
            continue
        # Retain prevention as a distinct diagnostic when no deviation was visible yet.
        anchor = signal if signal is not None else onset
        after = valid[valid >= anchor] if anchor is not None else []
        pivot = int(after[0] if len(after) else valid[-1])
        before_pivot = valid[valid < pivot]
        times = [pivot] + (list(dict.fromkeys([int(before_pivot[-1]), int(valid[0])]))
                           if before_pivot.size else [])
        for tick in times:
            j = int(np.searchsorted(ms, tick))
            visible = bool((off if kind == "pregrasp" else shifted)[j])
            candidates.append(dict(kind=kind, ms=tick, deviation_present=visible,
                                   role="correction" if visible else "prevention",
                                   tcp_minus_board_mm=rel[j,:2].tolist()))
    candidates.sort(key=lambda c: not c["deviation_present"])
    limited = r["limiter"]
    return dict(id=r["id"], failure=r["failure"], first_missing_event=r["first_missing_event"],
                last_event=max(events, key=events.get) if events else None, first_deviation_ms=onset,
                first_violation_ms=end if r["failure"] in ("collision","slip","drop","penetration",
                                                            "jump","unstable","joint_limit") else None,
                termination_ms=end, hypothesis=cause, evidence_ms=facts, candidates=candidates[:3],
                limited_fraction=limited["fraction"], limit_by_axis=limited["axis_limited"],
                max_verify_error_mm=r["max_verify_error_mm"])
