"""Read-only, 1 kHz assembly evaluation shared by expert and policy rollouts."""

from dataclasses import dataclass
from math import acos, degrees, hypot, isfinite
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from .build import URDF
from .robot import measure_jaws
from .task import SOCKET

EPS = 1e-10


@dataclass(slots=True)
class _Sample:
    """One post-integration physical observation, in metres, degrees and newtons."""

    tip_z: float
    tcp_z: float
    relative: np.ndarray
    radial: float
    tilt: float
    gap: float
    left: float
    right: float
    on_table: bool
    touching: bool
    support: bool


class EventJudge:
    """One per reset. Feed every post-forward tick, including the 300 ms warmup.

    No stage names, command signals or expert timing are needed. Call finish()
    when a recording ends early to classify an incomplete attempt.
    """

    def __init__(self, model):
        if abs(model.opt.timestep - .001) > EPS:
            raise ValueError("EventJudge requires a 1 ms simulation step")
        self.model = model
        self._peg = model.body("peg").id
        for i, kind in enumerate(model.eq_type):
            if (kind in (mj.mjtEq.mjEQ_WELD, mj.mjtEq.mjEQ_CONNECT)
                    and self._peg in (model.eq_obj1id[i], model.eq_obj2id[i])):
                raise ValueError("The peg must be free")
        self._dof = model.joint("peg_free").dofadr[0]
        self._tcp = model.site("tcp").id
        self._stem = model.geom("stem").id
        self._handle = model.geom("handle").id
        self._table = model.geom("worktop").id
        self._socket = set(np.flatnonzero(model.geom_bodyid == model.body("socket").id))
        self._pads = {model.geom(f"{side}_pad{j}").id: i
                      for i, side in enumerate(("left", "right")) for j in (1, 2)}
        self._force = np.empty(6)
        self._lower, self._upper = model.jnt_range[:6].T
        self._speed = np.array([float(j.find("limit").get("velocity"))
                                for j in ET.parse(URDF).findall("joint[@type='revolute']")])
        self.success = False
        self.failure = self.detail = None
        self.events_ms = {}
        self._ticks = self._grip_ms = self._lost_ms = self._high_ms = 0
        self._stable_ms = self._support_ms = 0
        self._prev_tip = self._start_z = self._reference = self._release_z = None
        self._peak_lift = self._max_slip = 0.
        self._ready = self._letting_go = False

    def _fail(self, code, detail):
        self.failure, self.detail = code, f"{self._ticks} ms: {detail}"
        self.success = False

    def _sample(self, data, tip):
        loads = [0., 0.]
        on_table = touching = support = False
        for i, contact in enumerate(data.contact):
            a, b = contact.geom
            part, other = (a, b) if a in (self._stem, self._handle) else (b, a)
            if part == self._stem and other == self._table:
                on_table = True
            elif part == self._handle and other in self._pads and self._ticks > 300:
                touching = True
                mj.mj_contactForce(self.model, data, i, self._force)
                loads[self._pads[other]] += float(self._force[0])
            elif (part in (self._stem, self._handle) and other in self._socket
                  and "hold" in self.events_ms):
                # The contact normal points from geom 1 toward geom 2.
                up = contact.frame[2] if b == self._handle else -contact.frame[2]
                if (part == self._handle and up > .95
                        and abs(contact.pos[2] - SOCKET[2]) <= .001):
                    mj.mj_contactForce(self.model, data, i, self._force)
                    support |= bool(self._force[0] > 0)
            else:
                names = [self.model.geom(g).name or f"geom {g}" for g in (a, b)]
                return self._fail("collision", f"{names}, penetration {-contact.dist*1000:.4f} mm")
        tcp = data.site_xpos[self._tcp]
        relative = data.site_xmat[self._tcp].reshape(3, 3).T @ (tip - tcp)
        radial = hypot(tip[0] - SOCKET[0], tip[1] - SOCKET[1])
        tilt = degrees(acos(min(1., max(-1., data.xmat[self._peg, 8]))))
        gap = measure_jaws(self.model, data)[0]
        return _Sample(float(tip[2]), float(tcp[2]), relative, radial, tilt, gap,
                       *loads, on_table, touching, support)

    def update(self, data):
        """Observe one mj_step followed by mj_forward. Never mutate MjData."""
        if self.failure:
            return
        self._ticks += 1
        if self._ticks > 15000 or data.time > 15 + EPS:
            return self._fail("timeout", "15 s limit exceeded")
        if (not isfinite(data.time) or abs(data.time - .001*self._ticks) > EPS
                or data.warning.number.any() or not np.isfinite(data.qpos).all()
                or not np.isfinite(data.qvel).all() or data.qfrc_applied.any()
                or data.xfrc_applied.any()):
            return self._fail("unstable", "invalid clock, warning, state or applied force")
        if (np.any(data.qpos[:6] < self._lower) or np.any(data.qpos[:6] > self._upper)
                or np.any(abs(data.qvel[:6]) > self._speed)):
            return self._fail("path_limit", "arm position or speed outside URDF limits")
        tip = data.xpos[self._peg]
        v = data.qvel[self._dof:self._dof+3]
        if self._prev_tip is not None and abs(tip - self._prev_tip - .001*v).max() > 1e-8:
            return self._fail("unstable", "discontinuous peg translation")
        self._prev_tip = tip.copy()
        sample = self._sample(data, tip)
        if sample is not None:
            self._assess(sample)

    def _assess(self, s):
        t, events = self._ticks, self.events_ms
        if t <= 300:
            if t == 300:
                if not s.on_table or abs(s.tip_z) > .0005 or s.tilt > 1 or s.gap < .080:
                    return self._fail("unstable", "failed to settle with jaws open")
                self._start_z = s.tip_z
                events["settled"] = t
            return
        lift = s.tip_z - self._start_z
        self._peak_lift = max(self._peak_lift, lift)
        load = min(s.left, s.right)
        if s.on_table:
            if "liftoff" in events:
                return self._fail("drop", "peg returned to worktop")
            grip = load >= 5 - EPS and .044 - EPS <= s.gap <= .047 + EPS
            self._grip_ms = self._grip_ms + 1 if grip else 0
            if self._grip_ms >= 100:
                events.setdefault("grasp", t)
                self._reference = s.relative.copy()
            return
        if self._grip_ms < 100:
            return self._fail("grasp_failed", "no sustained bilateral grasp before liftoff")
        events.setdefault("liftoff", t)
        depth = SOCKET[2] - s.tip_z
        centered = s.radial <= .003 + EPS
        if not self._letting_go:
            # During opening the pin can rebound slightly after reaching 23 mm.
            # A withdrawal or lateral departure invalidates that earlier event.
            if not centered or depth < .015 - EPS:
                self._ready = False
            if self._ready and load <= 0:
                self._letting_go = True
            else:
                slip = float(np.linalg.norm(s.relative - self._reference))
                self._max_slip = max(self._max_slip, slip)
                if slip > .001 + EPS:
                    return self._fail("slip", "peg moved over 1 mm in TCP frame")
                self._lost_ms = self._lost_ms + 1 if load <= 0 else 0
                if self._lost_ms >= 50:
                    return self._fail("drop", "lost bilateral contact for 50 ms")
                high = lift >= .100 - EPS and load > 0
                self._high_ms = self._high_ms + 1 if high else 0
                if high:
                    events.setdefault("lift", t)
                if self._high_ms >= 1000:
                    events.setdefault("hold", t)
                if "hold" in events and centered and load > 0 and depth >= .015 - EPS:
                    events.setdefault("insert", t)
                    if depth >= .023 - EPS:
                        events.setdefault("depth23", t)
                        self._ready = True
                if not s.touching and s.gap >= .055 - EPS:
                    return self._fail("release_failed", "opened before held insertion to 23 mm")
                return

        clear = not s.touching and s.gap >= .055 - EPS
        if self._release_z is None:
            if clear:
                self._release_z = s.tcp_z
                events["release"] = t
            return
        if not clear:
            return self._fail("release_failed", "renewed contact or closing after release")
        away = s.tcp_z - self._release_z >= .030 - EPS
        if away:
            events.setdefault("retreat", t)
        seated = away and centered and .023 - EPS <= depth <= .025 + EPS and s.tilt <= 3 + EPS
        self._stable_ms = self._stable_ms + 1 if seated else 0
        self._support_ms = self._support_ms + 1 if seated and s.support else 0
        self.success = self._stable_ms >= 500 and self._support_ms >= 100
        if self.success:
            events.setdefault("seated", t)

    def finish(self):
        """Classify an incomplete trace without using the expert's stop reason."""
        if not self.failure and not self.success:
            if self._ticks >= 15000:
                self._fail("timeout", "no completion within 15 s")
            else:
                for event, code in (("grasp", "grasp_failed"), ("hold", "hold_failed"),
                                    ("insert", "not_inserted"), ("depth23", "partial_insert"),
                                    ("release", "release_failed"), ("retreat", "release_failed")):
                    if event not in self.events_ms:
                        self._fail(code, f"missing {event}")
                        break
                else:
                    self._fail("unseated", "missing final stability or support")
        return self.summary()

    def summary(self):
        return {"success": self.success, "failure": self.failure, "detail": self.detail,
                "events_ms": dict(self.events_ms), "elapsed_ms": self._ticks,
                "peak_lift_mm": 1000*self._peak_lift, "max_slip_mm": 1000*self._max_slip,
                "stable_ms": self._stable_ms, "support_ms": self._support_ms}
