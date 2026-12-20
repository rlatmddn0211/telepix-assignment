"""CP5 expert on an independently replayed live Simulation. No policy training.

All poses are mm except inside IK. Only the disposable IK scratch data receives
joint assignments. Every command, including the stop, goes through Simulation.
"""
from copy import copy
from math import ceil

import mujoco as mj
import numpy as np

from ..control import MAX_ACCEL, PERIOD, STEPS, PlanError, RateLimitError, check_limits
from ..ik import DOWN
from .bench import SOLAR, TARGET
from .runner import LIMIT_MS

HIGH = SOLAR.pickup + SOLAR.tcp_above_center + 64.


def require(condition, code, reason):
    if not condition:
        raise PlanError(code, reason)


def _ik(model, scratch, pos, rotation, phase):
    """Local damped SE(3) solve for a continuously changing wrist orientation."""
    jac = np.empty((6, model.nv))
    site = scratch.site("tcp")
    for _ in range(22):
        mj.mj_fwdPosition(model, scratch)
        r = site.xmat.reshape(3, 3)
        require(np.trace(r.T @ rotation) > 1., "ik", "Orientation outside local IK")
        d = pos * .001 - site.xpos
        w = np.cross(r.T, rotation.T).sum(axis=0) / 2
        if max(abs(d)) < 2e-8 and max(abs(w)) < 1e-7:
            return scratch.qpos[:6].copy()
        mj.mj_jacSite(model, scratch, jac[:3], jac[3:], site.id)
        jac[3:] *= .15
        j = jac[:, :6]
        dq = j.T @ np.linalg.solve(j @ j.T + 1e-6*np.eye(6), np.r_[d, .15*w])
        scratch.qpos[:6] += dq / max(1., max(abs(dq))/.1)
    raise PlanError("ik", phase)


def _quaternion(rotation):
    quat = np.empty(4)
    mj.mju_mat2Quat(quat, np.ascontiguousarray(rotation).reshape(9))
    return quat


def _pose(data):
    tcp = data.site("tcp")
    return tcp.xpos.copy()*1000, tcp.xmat.reshape(3, 3).copy()


def path(model, scratch, initial, pos, rotation, seconds, phase):
    """Retimed rest-to-rest segment. Never jump to a fixed wrist on the first knot."""
    scratch.qpos[:6] = initial[:6]
    mj.mj_fwdPosition(model, scratch)
    origin, rot = _pose(scratch)
    u, v = _quaternion(rot), _quaternion(rotation)
    if u @ v < 0:
        v *= -1
    mat = np.empty(9)
    for count in range(round(seconds/PERIOD), 92, 2):
        scratch.qpos[:6] = initial[:6]
        points = [initial[:6]]
        for t in np.arange(1, count+1)/count:
            s = t**3 * (10 - 15*t + 6*t*t)
            a = u + (v-u)*s
            mj.mju_quat2Mat(mat, a / np.linalg.norm(a))
            points.append(_ik(model, scratch, origin+(pos-origin)*s, mat.reshape(3, 3), phase))
        try:
            check_limits(model, np.asarray(points), phase)
            return [np.r_[q, initial[6]] for q in points[1:]]
        except RateLimitError:
            continue
    raise PlanError("path_limit", phase)


def unchanged(before, sim, request, applied):
    require(applied is not None and np.array_equal(request, applied)
            and sim.limiter.limited == before, "path_limit", "New intervention by limiter")


class Expert:
    """Consume exactly one physical clone. Save complete suffix for independent replay."""

    def __init__(self, sim, kind):
        self.sim, self.kind = sim, kind
        self.start_ms = sim.ms
        self.before = sim.limiter.limited
        self.commands = []
        self.stage = "handover"
        self.scratch = copy(sim.data)
        self.metrics = {}

    def send(self, stage, command):
        self.stage = stage
        require(self.sim.ms+STEPS <= LIMIT_MS, "timeout", stage)
        applied = self.sim.advance(command)
        self.commands.append((stage, command))
        unchanged(self.before, self.sim, command, applied)
        judge = self.sim.judge
        require(not judge.failure, judge.failure, judge.detail)
        rows = np.asarray(self.sim.telemetry[-STEPS:])
        if self.kind == "A" and stage in ("brake", "reopen", "clear", "center", "descend"):
            require(not rows[:, 16].any() and np.all(rows[:, 15] > 0),
                    "contact", "Contact or loss of support before closing")
        if self.kind != "A" and stage in ("brake", "stabilize"):
            require(np.all(rows[:, 2:4] > 0), "slip", "Lost a pad during stabilization")
            if self.kind == "C":
                require(np.min(rows[:, 7]) >= 50, "lift", "Lost transport height")

    @property
    def current(self):
        return self.sim.limiter.applied.copy()

    def move(self, phase, xyz, seconds, rot=DOWN):
        self.stage = phase
        segment = path(self.sim.model, self.scratch, self.current, np.asarray(xyz),
                       rot, seconds, phase)
        for cmd in segment:
            self.send(phase, cmd)

    def hold(self, phase, seconds, closure=None):
        start = self.current
        steps = round(seconds / PERIOD)
        for t in np.arange(1, steps+1)/steps:
            cmd = start.copy()
            if closure is not None:
                cmd[6] += (closure - cmd[6]) * t*t*(3-2*t)
            self.send(phase, cmd)
            if self.sim.done:
                break

    def brake(self):
        # Match the previous applied velocity. Preserve a margin for float32 readback.
        velocity = self.sim.limiter.velocity.copy()
        count = max(1, ceil(max(abs(velocity))/(.97*MAX_ACCEL*PERIOD)))
        for remaining in reversed(range(count)):
            cmd = self.current
            cmd[:6] += velocity * PERIOD * remaining/count
            self.send("brake", cmd)
        self.metrics["brake_end_ms"] = self.sim.ms

    def pickup(self):
        board = self.sim.data.body("part").xpos.copy()*1000
        pick = board[2] + SOLAR.tcp_above_center
        if self.current[6] > 0:
            self.hold("reopen", .15, 0.)
        self.scratch.qpos[:6] = self.current[:6]
        mj.mj_fwdPosition(self.sim.model, self.scratch)
        tcp, _ = _pose(self.scratch)
        self.metrics["after_brake_delta_mm"] = (board[:2]-tcp[:2]).tolist()
        self.move("clear", [*tcp[:2], HIGH], max(.45, 1.1*np.sqrt(abs(HIGH-tcp[2])/64)))
        self.move("center", [*board[:2], HIGH], .45)
        self.move("descend", [*board[:2], pick], 1.15)
        row = self.sim.judge.telemetry()
        self.metrics["preclose_gap_mm"] = float(row[1])
        self.metrics["preclose_offset_mm"] = (row[9:12]-row[12:15]).tolist()
        require(row[1] > 83 + 2*abs(row[9]-row[12]), "clearance", "Insufficient lateral gap")
        self.hold("close", .75, SOLAR.grip)
        self.hold("grasp", .35)

    def lift(self):
        events = self.sim.judge.events_ms
        require("grasp" in events, "no_grasp", "No 100 ms bilateral grasp")
        tcp, rot = _pose(self.sim.data)
        self.move("lift", [*tcp[:2], HIGH], 1.10, rot)
        self.hold("hold", 1.)
        require("hold" in events, "lift", "Missing 1 second hold")

    def board_target(self, height):
        # Estimate tool-to-board transform from current physics, never change the
        # board itself or the judge's independently accumulated grasp reference.
        tcp, rot = _pose(self.sim.data)
        part = self.sim.data.body("part")
        transform = part.xmat.reshape(3, 3).T
        return np.r_[TARGET, height] - transform @ (part.xpos*1000 - tcp), transform @ rot

    def transport(self):
        goal, rot = self.board_target(SOLAR.goal + 64.)
        self.move("transfer", goal, 2.25, rot)
        self.metrics["transfer_end_ms"] = self.sim.ms
        self.metrics["transfer_error_mm"] = float(self.sim.judge.telemetry()[8])
        goal, rot = self.board_target(SOLAR.goal + 5.)
        self.move("align", goal, 1.05, rot)
        goal, rot = self.board_target(SOLAR.goal)
        self.move("seat", goal, 1.25, rot)
        self.hold("release", .75, 0.)
        self.move("retreat", [*goal[:2], HIGH], 1.05, rot)
        self.hold("verify", 1.)

    def run(self):
        sim, events = self.sim, self.sim.judge.events_ms
        require(self.kind in ("A", "B", "C") and "settled" in events and
                not sim.done and "seat" not in events, "ineligible", "Invalid handover")
        row = sim.judge.telemetry()
        if self.kind == "A":
            require("touch" not in events and row[15] > 0 and not row[16],
                    "ineligible", "Already touched or unsupported")
        else:
            require("touch" in events and min(row[2:4]) > 0 and
                    (row[15] > 0 or "liftoff" in events) and
                    (("hold" in events) == (self.kind == "C")),
                    "ineligible", "Expected continuous loaded contact")
        self.brake()
        if self.kind == "A":
            self.pickup()
        elif self.kind == "B":
            self.hold("stabilize", .35, SOLAR.grip)
        if self.kind != "C":
            self.lift()
        self.transport()
        result = sim.finish()
        require(result["success"], result["failure"], result["detail"])
        return result
