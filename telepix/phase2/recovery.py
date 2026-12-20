"""IK continuation from a replayed OreSat control boundary.

The caller verifies history (first grasp, lift/hold, no release or prior failure)
and remains responsible for the 1 kHz collision and task checks during playback.
Only copied MjData is used by the planner.
"""

from copy import copy

import mujoco as mj
import numpy as np

from ..control import (
    MAX_ACCEL,
    MAX_SPEED,
    PERIOD,
    PlanError,
    RateLimitError,
    check_limits,
    interpolate,
)
from ..cp4_control import MotionLimiter
from ..ik import DOWN, _solve
from ..robot import step
from .bench import SOLAR, TARGET
from .trial import alignment


_PICK = SOLAR.pickup + SOLAR.tcp_above_center  # mm
_HIGH = _PICK + 64.0
_SEAT = SOLAR.goal + SOLAR.tcp_above_center + SOLAR.release_above
_DV = MAX_ACCEL * PERIOD


def _guard(model, data, kind):
    """At handover and during braking, require only the expected contacts."""
    pad_ids = {
        model.geom(f"{side}_pad{i}").id: n
        for n, side in enumerate(("left", "right"))
        for i in (1, 2)
    }
    pcb = model.geom("pcb").id
    support = model.geom("support").id
    loads = np.zeros(2)
    supported = False
    wrench = np.empty(6)
    for idx, contact in enumerate(data.contact):
        a, b = contact.geom
        other = b if a == pcb else a if b == pcb else None
        if contact.dist < -0.0002:
            raise PlanError("penetration", "contact too deep at handover")
        mj.mj_contactForce(model, data, idx, wrench)
        if kind == "pregrasp" and other == support:
            supported |= wrench[0] > 0
        elif kind == "held" and other in pad_ids:
            loads[pad_ids[other]] += max(0.0, wrench[0])
        else:
            raise PlanError("ineligible", f"unexpected contact in {kind} handover")
    if kind == "pregrasp" and not supported:
        raise PlanError("ineligible", "PCB is no longer on the starting support")
    if kind == "held" and min(loads) <= 0:
        raise PlanError("ineligible", "requires loaded contact at both pads")
    if data.body("part").xmat[8] < np.cos(np.radians(3.0)):
        raise PlanError("slip", "excess PCB tilt")


def _brake(model, data, applied, velocity, kind):
    """Slow a moving command within its acceleration envelope on a physics copy."""
    result = []
    # For near-rest endpoints blend directly into the new move and check the
    # transition with the original limiter state before returning any command.
    speed = np.max(np.abs(velocity))
    if speed <= 0.45 * _DV:
        return result
    # Decelerate all axes together. Stopping each joint independently would
    # rotate the downward-facing wrist while it is close to the workpiece.
    steps = int(np.ceil(speed / (0.95 * _DV)))
    for remaining in reversed(range(steps)):
        goal = applied.copy()
        goal[:6] += PERIOD * velocity * remaining / steps
        for args in interpolate(applied[:6], goal[:6], applied[6], goal[6]):
            step(model, data, *args)
            mj.mj_forward(model, data)
            _guard(model, data, kind)
        result.append(goal)
        applied = goal
    return result


def _move(model, scratch, start, xyz_mm, duration, stage):
    """Join the preceding applied posture to a Cartesian goal with smooth timing."""
    scratch.qpos[:6] = start[:6]
    mj.mj_fwdPosition(model, scratch)
    origin = scratch.site("tcp").xpos.copy()
    target = np.asarray(xyz_mm) * 0.001
    count = round(duration / PERIOD)
    while True:
        scratch.qpos[:6] = start[:6]
        path = [start[:6]]
        for u in np.arange(1, count + 1) / count:
            s = u**3 * (10 - 15 * u + 6 * u * u)
            path.append(_solve(model, scratch, origin + s * (target - origin), stage))
        try:
            check_limits(model, np.asarray(path), stage)
            return [np.r_[q, start[6]] for q in path[1:]]
        except RateLimitError:
            if count >= 90:
                raise
            count += 2


def correction(model, data, applied, velocity, kind):
    """Return an iterator of (diagnostic phase, 7 absolute targets) at 20 Hz.

    The sign and size of an injected error are never inputs. Reject infeasible
    suffixes before yielding a single command. The original prefix, elapsed time
    and previous limiter state are retained by the caller.
    """
    from .runner import LIMIT_MS

    applied = np.array(applied, dtype=np.float64, copy=True)
    velocity = np.array(velocity, dtype=np.float64, copy=True)
    if kind not in ("pregrasp", "held"):
        raise PlanError("ineligible", "unknown recovery kind")
    if (
        applied.shape != (7,)
        or velocity.shape != (6,)
        or not np.isfinite(applied).all()
        or not np.isfinite(velocity).all()
        or not 0 <= applied[6] <= 1
        or np.max(np.abs(velocity)) > MAX_SPEED + 1e-9
        or not np.isfinite(data.qpos).all()
        or not np.isfinite(data.qvel).all()
        or data.warning.number.any()
        or not np.isfinite(data.time)
        or abs(model.opt.timestep - 0.001) > 1e-10
    ):
        raise PlanError("ineligible", "invalid handover inputs")
    if kind == "pregrasp" and applied[6] > 1e-8:
        raise PlanError("ineligible", "closing has already started")
    _guard(model, data, kind)
    scratch = copy(data)
    entry = "approach" if kind == "pregrasp" else "transfer"
    plan = [(entry, goal) for goal in _brake(model, scratch, applied, velocity, kind)]
    part = scratch.body("part")
    tcp = scratch.site("tcp")
    board = part.xpos.copy() * 1000
    rotation = part.xmat.reshape(3, 3).copy()
    goal = TARGET.copy()
    if kind == "held":
        # Transport measured grasp offset to the planner's DOWN frame. This is
        # a new target only. The grasp reference used by the judge never moves.
        to_goal = DOWN @ tcp.xmat.reshape(3, 3).T
        goal -= (to_goal @ (board - tcp.xpos * 1000))[:2]
        rotation = to_goal @ rotation
    if alignment(TARGET, rotation, SOLAR) > SOLAR.tolerance:
        raise PlanError("alignment", "fixed wrist cannot correct board rotation")

    def current():
        return plan[-1][1] if plan else applied

    def move(stage, xy, z, duration):
        segment = _move(model, scratch, current(), (*xy, z), duration, stage)
        plan.extend((stage, q) for q in segment)

    def hold(stage, duration, closure=None):
        start = current()
        count = round(duration / PERIOD)
        for u in np.arange(1, count + 1) / count:
            command = start.copy()
            if closure is not None:
                command[6] += (closure - start[6]) * u * u * (3 - 2 * u)
            plan.append((stage, command))

    # Raise clear of the part/fixture before any lateral correction. Start from
    # the applied command's FK, not the measured pose which has tracking lag.
    scratch.qpos[:6] = current()[:6]
    mj.mj_fwdPosition(model, scratch)
    xyz = scratch.site("tcp").xpos.copy() * 1000
    if xyz[2] < _HIGH - 0.01:
        move(entry, xyz[:2], _HIGH, 1.10)

    if kind == "pregrasp":
        move("approach", board[:2], _HIGH, 0.40)
        move("descend", board[:2], _PICK, 1.15)
        hold("close", 0.75, SOLAR.grip)
        hold("grasp", 0.35)
        move("lift", board[:2], _HIGH, 1.10)
        hold("hold", 1.00)
        move("transfer", goal, _HIGH, 2.25)
    else:
        move("transfer", goal, _HIGH, 0.40)
    move("align", goal, _PICK + 5.0, 1.05)
    move("seat", goal, _SEAT, 1.25)
    hold("release", 0.75, 0.0)
    move("retreat", goal, _HIGH, 1.05)
    hold("verify", 1.00)

    if round(data.time * 1000) + len(plan) * round(PERIOD * 1000) > LIMIT_MS:
        raise PlanError("timeout", "insufficient remaining time for complete correction")
    limiter = MotionLimiter(model)
    limiter.applied = applied
    limiter.velocity = velocity
    for stage, cmd in plan:
        if not np.allclose(limiter.apply(cmd), cmd, atol=1e-10, rtol=0):
            raise PlanError("path_limit", f"{stage}: correction would be clipped")
    return iter(plan)
