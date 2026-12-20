"""Continuous top-down TCP paths for the CP2 insertion task."""

from copy import copy

import mujoco as mj
import numpy as np

from .build import HOME
from .control import PERIOD, STEPS, PlanError, RateLimitError, check_limits, interpolate
from .task import SOCKET

DOWN = np.diag([1.0, -1.0, -1.0])
PICK_Z = 0.04216
# Initialization, close, verify, hold, release and final seat check in docs/CP2.md.
FIXED_SECONDS = 0.30 + 0.70 + 0.50 + 1.00 + 0.55 + 0.50
MAX_SECONDS = 15.0


def _solve(model, scratch, target, phase):
    """Local damped least squares, initialized from the previous unwrapped pose."""
    jac = np.empty((6, model.nv))
    tcp = scratch.site("tcp")
    for iteration in range(21):
        mj.mj_fwdPosition(model, scratch)
        rotation = tcp.xmat.reshape(3, 3)
        delta = target - tcp.xpos
        # The skew residual is sin(angle) * axis. Do not accept a flipped wrist.
        if np.trace(rotation.T @ DOWN) <= 1:
            raise PlanError("ik_failed", f"{phase}: wrist outside local IK region for {target}")
        rot = np.cross(rotation.T, DOWN.T).sum(axis=0) / 2
        distance, angle = np.linalg.norm(delta), np.linalg.norm(rot)
        if distance < 1e-6 and angle < 1e-5:
            return scratch.qpos[:6].copy()
        if iteration == 20:
            break
        mj.mj_jacSite(model, scratch, jac[:3], jac[3:], tcp.id)
        jac[3:] *= 0.15
        j = jac[:, :6]
        residual = np.concatenate((delta, 0.15 * rot))
        dq = j.T @ np.linalg.solve(j @ j.T + 1e-6 * np.eye(6), residual)
        # Small unwrapped increments keep J4 near +pi across the branch cut.
        scratch.qpos[:6] += dq / max(1, np.max(abs(dq)) / 0.1)
    raise PlanError("ik_failed", f"{phase}: target {target}, residual "
                    f"{1000 * distance:.4g} mm, {np.degrees(np.arcsin(angle)):.4g} deg")


def check_collisions(model, scratch, path, phase):
    """Evaluate open-hand arm geometry at every servo sample, including the end."""
    robot = model.body_rootid[model.geom_bodyid] == model.body("base_link").id

    def check(q, tick):
        scratch.qpos[:6] = q
        mj.mj_fwdPosition(model, scratch)
        if not scratch.ncon:
            return
        for c in scratch.contact:
            a, b = c.geom
            if not (robot[a] or robot[b]):
                continue
            names = [model.geom(i).name or model.body(model.geom_bodyid[i]).name
                     for i in (a, b)]
            # The moving pin is evaluated in the physical rollout, never welded here.
            if "stem" in names or "handle" in names:
                continue
            raise PlanError("collision", f"{phase} at {tick} ms: {names}, "
                            f"distance {1000 * c.dist:.4f} mm")

    for i, (a, b) in enumerate(zip(path[:-1], path[1:])):
        for j, (q, _, _) in enumerate(interpolate(a, b, 0, 0)):
            check(q, i * STEPS + j)
    check(path[-1], (len(path) - 1) * STEPS)


def check_path(model, data, path, phase="path"):
    """Validate an arbitrary rest-to-rest command path against an open-hand copy."""
    path = np.asarray(path, dtype=float)
    if path.ndim != 2 or path.shape[1] != 6 or len(path) < 2:
        raise PlanError("path_limit", f"{phase}: need at least two six-axis waypoints")
    if not np.isclose(model.opt.timestep * STEPS, PERIOD):
        raise PlanError("path_limit", "CP2 requires a 1 ms physics step")
    check_limits(model, path, phase)
    scratch = copy(data)
    scratch.qpos[6:14] = model.key("home").qpos[6:14]
    check_collisions(model, scratch, path, phase)


def plan(model, data, xy, pick_z=PICK_Z, insert_depth=0.023):
    """Plan from home without changing the live robot, pin or simulation clock.

    Each matrix includes both endpoints. Durations and distances follow docs/CP2.md.
    """
    if not np.isclose(model.opt.timestep * STEPS, PERIOD):
        raise PlanError("path_limit", "CP2 requires a 1 ms physics step")
    if not np.allclose(data.qpos[:6], HOME, atol=1e-3, rtol=0):
        raise PlanError("path_limit", "CP2 must start at home")
    x, y = xy
    if not np.isfinite([x, y, pick_z, insert_depth]).all():
        raise PlanError("ik_failed", "Target coordinates must be finite")
    high = pick_z + 0.102
    phases = [
        ("approach", 2.00, (x, y, high)),
        ("descend", 1.20, (x, y, pick_z)),
        ("lift", 1.20, (x, y, high)),
        ("transfer", 2.40, (*SOCKET[:2], high)),
        ("align", 1.00, (*SOCKET[:2], pick_z + SOCKET[2] + 0.010)),
        ("insert", 1.65, (*SOCKET[:2], pick_z + SOCKET[2] - insert_depth)),
        ("retreat", 1.10, (*SOCKET[:2], high)),
    ]
    scratch = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, scratch, model.key("home").id)
    mj.mj_fwdPosition(model, scratch)
    start = scratch.site("tcp").xpos.copy()
    result = {}
    # Reserve the entire nominal sequence up front. The remaining 18 periods
    # are shared across all segments. No physics rollout occurs during retiming.
    spare = round((MAX_SECONDS - FIXED_SECONDS) / PERIOD)
    spare -= sum(round(seconds / PERIOD) for _, seconds, _ in phases)
    if spare < 0:
        raise PlanError("path_limit", "Nominal trajectory exceeds 15 s budget")
    for phase, duration, goal in phases:
        n = round(duration / PERIOD)
        end = np.array(goal)
        initial = scratch.qpos[:6].copy()
        while True:
            scratch.qpos[:6] = initial
            path = np.empty((n + 1, 6))
            path[0] = initial
            for i in range(1, n + 1):
                u = i / n
                s = u**3 * (10 - 15*u + 6*u**2)
                path[i] = _solve(model, scratch, start + s * (end - start), phase)
            try:
                check_limits(model, path, phase)
                break
            except RateLimitError as exc:
                if not spare:
                    raise PlanError("path_limit", f"{exc}, 15 s budget exhausted") from exc
                spare -= 1
                n += 1
        check_collisions(model, scratch, path, phase)
        result[phase] = path
        start = end
    return result
