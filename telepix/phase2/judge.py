"""Stage-independent solar PCB events from post-forward 1 kHz measurements."""

from dataclasses import dataclass
from math import acos, degrees, hypot, isfinite
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from ..build import URDF
from ..robot import measure_jaws
from .bench import HOLES, SOLAR, TARGET, TOP


EVENTS = ("settled", "grasp", "liftoff", "lift", "hold", "seat", "release",
          "retreat", "staged", "strict")
TELEMETRY = (
    "ms", "gap_mm", "left_N", "right_N", "support_N", "slip_mm", "tilt_deg",
    "lift_mm", "error_mm", "tcp_x_mm", "tcp_y_mm", "tcp_z_mm", "part_x_mm",
    "part_y_mm", "part_z_mm", "start_N", "pad_contact", "penetration_mm",
    *(f"hole_{i}_{axis}_mm" for i in range(len(HOLES)) for axis in ("x", "y")),
)
_BOTTOM = HOLES - [0, 0, SOLAR.half_height]
_EPS = 1e-10


@dataclass(slots=True)
class _Reading:
    """Lengths in mm. Load on the frame excludes the initial stand."""
    part: np.ndarray
    tcp: np.ndarray
    relative: np.ndarray
    gap: float
    left: float
    right: float
    stand: bool
    touching: bool
    support: float
    tilt: float
    error: float


class SolarJudge:
    """Use one judge per reset. No expert, action, plan clock or policy input."""

    def __init__(self, model):
        if abs(model.opt.timestep - .001) > _EPS:
            raise ValueError("SolarJudge requires a 1 ms timestep")
        self.model = model
        self._pcb = model.geom("pcb").id
        self._part = model.body("part").id
        if (model.joint("part_free").type[0] != mj.mjtJoint.mjJNT_FREE
                or model.geom_bodyid[self._pcb] != self._part or model.neq != 3):
            raise ValueError("expected free PCB and stock gripper linkages")
        self._tcp = model.site("tcp").id
        self._stand = model.geom("support").id
        self._frame = {model.geom(f"land_{i}").id for i in (0, 1)}
        self._pads = {model.geom(f"{side}_pad{i}").id: k
                      for k, side in enumerate(("left", "right")) for i in (1, 2)}
        self._names = [model.geom(i).name or model.body(model.geom_bodyid[i]).name
                       for i in range(model.ngeom)]
        self._speed = np.array([float(j.find("limit").get("velocity"))
                                for j in ET.parse(URDF).findall("joint[@type='revolute']")])
        self._lower, self._upper = model.jnt_range[:6].T
        self._predicted = model.key("home").qpos.copy()
        self._force = np.empty(6)
        self._row = np.zeros(len(TELEMETRY))
        self.events_ms = {}
        self.success = False
        self.failure = self.detail = None
        self._ticks = self._grasp = self._hold = self._stable = self._strict = 0
        self._peak = self._max_slip = self._max_tilt = self._penetration = 0.
        self._start_z = SOLAR.pickup
        self._start_xy = self._reference = self._release_z = None
        self._opening = False
        self._max_error = None

    def _fail(self, code, detail):
        if self.failure is None:
            self.failure, self.detail = code, f"{self._ticks} ms: {detail}"
            self.success = False

    def _observe(self, d):
        p = d.xpos[self._part] * 1000
        tcp = d.site_xpos[self._tcp] * 1000
        rel = (p - tcp) @ d.site_xmat[self._tcp].reshape(3, 3)
        rot = d.xmat[self._part].reshape(3, 3)
        delta = p[:2] - TARGET + (_BOTTOM @ rot.T - _BOTTOM)[:, :2]
        err = float(np.sqrt((delta * delta).sum(axis=1).max()))
        tilt = degrees(acos(min(1., max(-1., rot[2, 2]))))
        gap = 1000 * measure_jaws(self.model, d)[0]
        slip = float(np.linalg.norm(rel - self._reference)) if (
            self._reference is not None and not self._opening) else 0.
        pad = [0., 0.]
        start = support = penetration = 0.
        stand = touching = False
        for i, c in enumerate(d.contact):
            a, b = c.geom
            penetration = max(penetration, -1000 * c.dist)
            other = b if a == self._pcb else a if b == self._pcb else None
            if other is not None:
                mj.mj_contactForce(self.model, d, i, self._force)
                load = max(0., float(self._force[0]))
                # MuJoCo's normal points from the first geom toward the second.
                nz = c.frame[2] if b == self._pcb else -c.frame[2]
                if other == self._stand:
                    stand = True
                    start += load
                    continue
                if other in self._pads:
                    touching = True
                    pad[self._pads[other]] += load
                    # A pad descending onto the PCB face is a collision even
                    # when only one finger touches and the board stays still.
                    if self._ticks > 300 and abs(nz) < .5:
                        continue
                if (other in self._frame and "hold" in self.events_ms
                        and nz > .9 and abs(c.pos[2] * 1000 - TOP) < .2):
                    support += load
                    continue
            self._fail("collision", f"{self._names[a]} / {self._names[b]}")
        self._penetration = max(self._penetration, penetration)
        self._max_tilt = max(self._max_tilt, tilt)
        self._row[:18] = (self._ticks, gap, *pad, support, slip, tilt,
                          p[2] - self._start_z, err, *tcp, *p, start, touching, penetration)
        self._row[18:] = delta.ravel()
        if penetration > .2:
            self._fail("penetration", f"penetration {penetration:.5f} mm")
        return _Reading(p, tcp, rel, gap, *pad, stand, touching, support, tilt, err)

    def telemetry(self):
        """One independent row in TELEMETRY order including the terminal tick."""
        return self._row.copy()

    def update(self, data):
        """Consume exactly one post-step measurement without changing MjData."""
        if self.failure:
            return
        self._ticks += 1
        self._row[0] = self._ticks
        if (not isfinite(data.time) or abs(data.time - self._ticks * .001) > _EPS
                or data.warning.number.any() or not np.isfinite(data.qpos).all()
                or not np.isfinite(data.qvel).all() or data.qfrc_applied.any()
                or data.xfrc_applied.any()):
            return self._fail("unstable", "clock, numerical warning, state or external force")
        if (np.any(data.qpos[:6] < self._lower) or np.any(data.qpos[:6] > self._upper)
                or np.any(abs(data.qvel[:6]) > self._speed)):
            return self._fail("joint_limit", "arm position or speed exceeds URDF limit")
        # Semi-implicit integration must explain the measured position change,
        # including the free PCB's quaternion and all gripper joints.
        mj.mj_integratePos(self.model, self._predicted, data.qvel, .001)
        if abs(data.qpos - self._predicted).max() > 1e-8:
            return self._fail("jump", "unexplained position or orientation change")
        self._predicted[:] = data.qpos
        sample = self._observe(data)
        if not self.failure:
            self._assess(sample)

    def _assess(self, s):
        t, events = self._ticks, self.events_ms
        if t <= 300:
            if t == 300:
                if (not s.stand or s.tilt > 1 or s.gap < 80
                        or abs(s.part[2] - SOLAR.pickup) > .1):
                    return self._fail("unstable", "PCB did not settle with open jaws")
                self._start_z = float(s.part[2])
                self._start_xy = s.part[:2].copy()
                events["settled"] = t
            return
        lift = float(s.part[2]) - self._start_z
        self._peak = max(self._peak, lift)
        held = min(s.left, s.right) > 0
        if "liftoff" not in events:
            if s.touching:
                events.setdefault("touch", t)
            if s.stand:
                if "grasp" in events and not held:
                    return self._fail("slip", "lost grasp on the stand")
                self._grasp = self._grasp + 1 if held else 0
                if self._grasp == 100:
                    events["grasp"] = t
                    self._reference = s.relative.copy()
                return
            if "grasp" not in events:
                # A one-sided elastic tap can unload the stand momentarily.
                self._grasp = 0
                if lift > .1:
                    self._fail("no_grasp", "lifted without 100 ms of bilateral contact")
                return
            events["liftoff"] = t
        if s.stand:
            return self._fail("drop", "returned to the initial stand")
        if not self._opening:
            slip = float(np.linalg.norm(s.relative - self._reference))
            self._max_slip = max(self._max_slip, slip)
            if slip > 1 + _EPS or s.tilt > 3 + _EPS:
                return self._fail("slip", "slip over 1 mm or tilt over 3 deg")
            if held:
                high = lift >= 50 - _EPS
                self._hold = self._hold + 1 if high else 0
                if high:
                    events.setdefault("lift", t)
                if self._hold >= 1000:
                    events.setdefault("hold", t)
                if "hold" in events:
                    if hypot(*(s.part[:2] - self._start_xy)) >= 5:
                        events.setdefault("transfer", t)
                    if s.error <= 1:
                        events.setdefault("align", t)
                    if s.support > 0:
                        events.setdefault("seat", t)
                return
            # Some elastic rebounds briefly unload the frame while the
            # fingers open. Require prior load and the nominal seating height.
            if "seat" not in events or abs(s.part[2] - SOLAR.goal) > .1 + _EPS:
                return self._fail("slip", "lost bilateral load before seating")
            self._opening = True
        if self._release_z is None:
            if held:
                return self._fail("release", "second bilateral grasp during release")
            if not s.touching and s.gap >= 80 - _EPS:
                events["release"] = t
                self._release_z = float(s.tcp[2])
            return
        if s.touching or s.gap < 80 - _EPS:
            return self._fail("release", "recontact or closure after release")
        away = s.tcp[2] - self._release_z >= 30 - _EPS
        if not away:
            if "retreat" in events:
                return self._fail("release", "withdrawal clearance lost")
            return
        events.setdefault("retreat", t)
        self._max_error = max(self._max_error or 0., s.error)
        stable = (s.support > 0 and s.tilt <= .5 + _EPS
                  and abs(s.part[2] - SOLAR.goal) <= .1 + _EPS and s.error <= .5 + _EPS)
        strict = stable and s.error <= SOLAR.tolerance + _EPS
        if self.success and not strict:
            return self._fail("unstable_seat", "lost verified alignment before the last command ended")
        self._stable = self._stable + 1 if stable else 0
        self._strict = self._strict + 1 if strict else 0
        if self._stable >= 1000:
            events.setdefault("staged", t)
        if self._strict >= 1000:
            events.setdefault("strict", t)
            self.success = True

    def finish(self):
        """Classify unfinished attempts at the caller's time limit or end of trace."""
        if not self.failure and not self.success:
            for event, code in (("settled", "unstable"), ("grasp", "no_grasp"),
                                ("liftoff", "lift"), ("hold", "lift"), ("seat", "unstable_seat"),
                                ("release", "release"), ("retreat", "release"),
                                ("staged", "unstable_seat"), ("strict", "alignment")):
                if event not in self.events_ms:
                    self._fail(code, f"missing {event}")
                    break
        return self.summary()

    def summary(self):
        return {
            "success": self.success,
            "failure": self.failure,
            "detail": self.detail,
            "events_ms": dict(self.events_ms),
            "elapsed_ms": self._ticks,
            "first_missing_event": next((k for k in EVENTS if k not in self.events_ms), None),
            "staged": "staged" in self.events_ms,
            "max_verify_error_mm": self._max_error,
            "final_error_mm": float(self._row[8]),
            "peak_lift_mm": self._peak,
            "max_slip_mm": self._max_slip,
            "max_tilt_deg": self._max_tilt,
            "max_penetration_mm": self._penetration,
            "stable_ms": self._stable,
            "strict_ms": self._strict,
            "grasp_ms": self._grasp,
        }
