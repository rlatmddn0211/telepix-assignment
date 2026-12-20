"""CP2 physical evidence and ordered success criteria, sampled every millisecond."""

from math import acos, degrees, hypot, isfinite

import mujoco as mj
import numpy as np

from .task import SOCKET


TRANSPORT = ("lift", "hold", "transfer", "align", "insert")
OPENING = ("release", "retreat", "verify")
EPS = 1e-10


class Metrics:
    """One instance per episode. The expert supplies phase names, never pass flags."""

    def __init__(self, model):
        if abs(model.opt.timestep - .001) > EPS:
            raise ValueError("CP2 requires 1 ms physics ticks")
        self.model = model
        self._peg = model.body("peg").id
        for i, kind in enumerate(model.eq_type):
            if (kind in (mj.mjtEq.mjEQ_WELD, mj.mjtEq.mjEQ_CONNECT)
                    and self._peg in (model.eq_obj1id[i], model.eq_obj2id[i])):
                raise ValueError("The peg must not be attached by a weld or connect constraint")
        self._tcp = model.site("tcp").id
        self._dof = model.joint("peg_free").dofadr[0]
        self._handle = model.geom("handle").id
        self._stem = model.geom("stem").id
        self._table = model.geom("worktop").id
        self._socket = set(np.flatnonzero(model.geom_bodyid == model.body("socket").id))
        self._pads = np.array([model.geom(f"{side}_pad{i}").id
                               for side in ("left", "right") for i in (1, 2)])
        self._pad_sizes = model.geom_size[self._pads]
        self._side = {pad: i // 2 for i, pad in enumerate(self._pads)}
        self._force = np.empty(6)

        self.failure, self.detail, self.success = None, "", False
        self.depth = self.radial = self.tilt = self.gap = self.slip = self.lift = 0.
        self.left = self.right = self.socket_force = self.retreat = 0.
        self.bilateral = self.support = self.grip_ok = False
        self.held = self.inserted = self.released = False
        self.held_ms = self.stable_ms = self.support_ms = 0
        self._ticks = self._grip_ms = self._lost_ms = 0
        self._prev_tip = self._start_z = self._relative = self._release_z = None
        self._ready = self._lifted_off = self._touching = False
        self._previous_stage = ""
        self._grip_left = self._grip_right = self._grip_gap = 0.
        self._peak_lift = self._max_slip = self._max_penetration = self._peak_socket = 0.
        self._deepest_held = self._release_depth = 0.

    def _fail(self, code, reason):
        self.failure = code
        self.detail = f"{self._ticks} ms: {reason}"

    def _jaw_gap(self, data, axis):
        # Same projection as robot.measure_jaws with the four boxes indexed once.
        rotations = data.geom_xmat[self._pads].reshape(4, 3, 3)
        extent = (abs(axis @ rotations) * self._pad_sizes).sum(axis=1)
        edges = data.geom_xpos[self._pads] @ axis
        edges[:2] *= -1
        edges -= extent
        return float(min(edges[:2]) + min(edges[2:]))

    def _contacts(self, data, stage):
        loads = [0., 0.]
        self._touching = on_table = self.support = False
        self.socket_force = 0.
        for i, contact in enumerate(data.contact):
            a, b = contact.geom
            self._max_penetration = max(self._max_penetration, -contact.dist)
            part, other = (a, b) if a in (self._stem, self._handle) else (b, a)
            if part == self._stem and other == self._table:
                if self._lifted_off or stage in OPENING:
                    return self._fail("drop", "stem returned to the worktop")
                on_table = True
                continue
            if (part == self._handle and other in self._side
                    and stage not in ("settle", "approach", "descend")):
                self._touching = True
                mj.mj_contactForce(self.model, data, i, self._force)
                loads[self._side[other]] += float(self._force[0])
                continue
            if (part in (self._stem, self._handle) and other in self._socket
                    and (stage == "insert" or stage in OPENING)):
                mj.mj_contactForce(self.model, data, i, self._force)
                self.socket_force += float(self._force[0])
                # Normals go from geom 1 to geom 2. Require an upward load
                # on the shoulder at the top face, never just a side contact.
                up = contact.frame[2] if b == self._handle else -contact.frame[2]
                if (part == self._handle and self._force[0] > 0 and up > .95
                        and abs(contact.pos[2] - SOCKET[2]) <= .001):
                    self.support = True
                continue
            names = [self.model.geom(g).name or f"geom {g}" for g in (a, b)]
            return self._fail("collision", f"{names}, penetration {-contact.dist * 1000:.4f} mm")
        if stage == "lift" and not on_table:
            self._lifted_off = True
        self.left, self.right = loads
        self._peak_socket = max(self._peak_socket, self.socket_force)

    def update(self, data, stage):
        """Read one post-step state after mj_forward, starting at t = 0.001."""
        if self.failure or self.success:
            return
        self._ticks += 1
        if self._ticks > 15000 or data.time > 15 + EPS:
            return self._fail("timeout", "15 s limit exceeded")
        if (not isfinite(data.time) or abs(data.time - self._ticks * .001) > EPS
                or data.warning.number.any() or not np.isfinite(data.qpos).all()
                or not np.isfinite(data.qvel).all()):
            return self._fail("unstable", f"t={data.time}, warnings={data.warning.number}")
        if data.qfrc_applied.any() or data.xfrc_applied.any():
            return self._fail("unstable", "external force applied")
        tip = data.xpos[self._peg]
        # With implicitfast a free body's translation integrates the new velocity.
        v = data.qvel[self._dof:self._dof + 3]
        if self._prev_tip is not None and abs(tip - self._prev_tip - .001 * v).max() > 1e-8:
            return self._fail("unstable", "discontinuous peg translation")
        self._prev_tip = tip.copy()
        if stage == "settle":
            self._start_z = float(tip[2])
        if self._start_z is None:
            return self._fail("grasp_failed", "missing settled peg height")
        self.lift = float(tip[2]) - self._start_z
        self._peak_lift = max(self._peak_lift, self.lift)
        self.depth = SOCKET[2] - float(tip[2])
        self.radial = hypot(tip[0] - SOCKET[0], tip[1] - SOCKET[1])
        self.tilt = degrees(acos(min(1., max(-1., data.xmat[self._peg, 8]))))
        tcp = data.site_xpos[self._tcp]
        rotation = data.site_xmat[self._tcp].reshape(3, 3)
        self.gap = self._jaw_gap(data, rotation[:, 0])
        self._contacts(data, stage)
        if not self.failure:
            self._judge(stage, rotation.T @ (tip - tcp), float(tcp[2]))

    def _judge(self, stage, relative, tcp_z):
        """Advance only on measured evidence in the corresponding phase."""
        self.bilateral = min(self.left, self.right) > 0
        self.released = stage in OPENING and self.gap >= .055 - EPS and not self._touching
        if stage != self._previous_stage:
            if stage == "grasp":
                self._grip_ms = 0
            elif stage == "hold":
                self.held_ms = 0
            elif stage == "verify":
                self.stable_ms = self.support_ms = 0
            self._previous_stage = stage
        if stage == "grasp":
            gripping = min(self.left, self.right) >= 5 - EPS and .044 - EPS <= self.gap <= .047 + EPS
            self._grip_ms = self._grip_ms + 1 if gripping else 0
            self.grip_ok = self._grip_ms >= 100
            self._relative = relative.copy()
            self._grip_left, self._grip_right, self._grip_gap = self.left, self.right, self.gap
        elif stage in TRANSPORT:
            if not self.grip_ok:
                return self._fail("grasp_failed", "missing 100 ms bilateral grasp")
            self.slip = float(np.linalg.norm(relative - self._relative))
            self._max_slip = max(self._max_slip, self.slip)
            self._lost_ms = 0 if self.bilateral else self._lost_ms + 1
            if self._lost_ms >= 50:
                return self._fail("drop", "lost bilateral contact for 50 ms")
            if self.slip > .001 + EPS:
                return self._fail("slip", f"relative tip motion {self.slip * 1000:.4f} mm")
            if stage == "hold":
                high = self.lift >= .100 - EPS and self.bilateral
                self.held_ms = self.held_ms + 1 if high else 0
                self.held = self.held_ms >= 1000
            elif stage != "lift" and not self.held:
                return self._fail("grasp_failed", "missing 1 s hold at 100 mm")
            if stage == "insert":
                centered = self.radial <= .003 + EPS and self.bilateral
                if centered:
                    self._deepest_held = max(self._deepest_held, self.depth)
                    self.inserted |= self.depth >= .015 - EPS
                self._ready = centered and self.depth >= .023 - EPS
                self._release_depth = self.depth
        elif stage in OPENING:
            if not (self.held and self.inserted and self._ready):
                return self._fail("release_failed", "opened before held insertion to 23 mm")
            if stage == "release":
                if self.released and self._release_z is None:
                    self._release_z = tcp_z
                return
            if self._release_z is None or not self.released:
                return self._fail("release_failed", "incomplete opening or renewed hand contact")
            self.retreat = tcp_z - self._release_z
            if stage == "verify":
                seated = (self.retreat >= .030 - EPS and .023 - EPS <= self.depth <= .025 + EPS
                          and self.radial <= .003 + EPS and self.tilt <= 3 + EPS)
                self.stable_ms = self.stable_ms + 1 if seated else 0
                self.support_ms = self.support_ms + 1 if seated and self.support else 0
                self.success = self.stable_ms >= 500 and self.support_ms >= 100

    def summary(self):
        """Flat scalar values for JSON reports, with units in field names."""
        return {
            "peak_lift_mm": self._peak_lift * 1000, "held_ms": self.held_ms,
            "grip_left_N": self._grip_left, "grip_right_N": self._grip_right,
            "grip_gap_mm": self._grip_gap * 1000, "max_slip_mm": self._max_slip * 1000,
            "deepest_held_mm": self._deepest_held * 1000, "release_depth_mm": self._release_depth * 1000,
            "retreat_mm": self.retreat * 1000, "stable_ms": self.stable_ms, "support_ms": self.support_ms,
            "depth_mm": self.depth * 1000, "radial_mm": self.radial * 1000, "tilt_deg": self.tilt,
            "gap_mm": self.gap * 1000, "left_N": self.left, "right_N": self.right,
            "socket_force_N": self.socket_force, "max_socket_force_N": self._peak_socket,
            "max_penetration_mm": float(self._max_penetration * 1000),
        }
