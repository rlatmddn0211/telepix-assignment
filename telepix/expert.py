"""CP2 deterministic contact-based pick, carry, insert and release."""

from collections import deque
from dataclasses import dataclass, field
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from .build import HOME, URDF
from .control import PlanError, interpolate
from .ik import check_path, plan
from .metrics import Metrics
from .robot import measure_jaws, step
from .task import CENTER, SOCKET, reset_task

# Motion durations come from the IK paths. The other stages count 20 Hz commands.
STAGES = ("settle", "approach", "descend", "close", "grasp", "lift", "hold",
          "transfer", "align", "insert", "release", "retreat", "verify")
DWELL = {"settle": 6, "close": 14, "grasp": 10, "hold": 20, "release": 11, "verify": 10}
DEPTH = 0.023
GRIP = 0.52


@dataclass
class Frame:
    """A state at a control boundary. 'action' targets the NEXT boundary."""
    time: float
    stage: str
    qpos: np.ndarray
    qvel: np.ndarray
    action: np.ndarray | None
    gap: float
    depth: float
    radial: float
    tilt: float
    left: float
    right: float
    slip: float
    socket_force: float


@dataclass
class Episode:
    report: dict
    frames: list[Frame] = field(default_factory=list)


class _Rollout:
    def __init__(self, model, xy, grip):
        self.model = model
        self.data = reset_task(model, xy)
        self.target = mj.MjData(model)  # Only used for FK of the commanded arm pose.
        self.metrics = Metrics(model)
        tip = self.data.body("peg").xpos
        self.metrics.gap = measure_jaws(model, self.data)[0]
        self.metrics.radial = float(np.linalg.norm(tip[:2] - SOCKET[:2]))
        self.metrics.depth = SOCKET[2] - float(tip[2])
        self.episode = Episode({"xy_m": [float(x) for x in xy],
                                "xy_mm": [round(1000*x, 4) for x in xy],
                                "closure": grip, "stages": []})
        self.q, self.g = HOME.copy(), 0.0
        self.grip = grip
        self.speed_limits = np.array([float(j.find("limit").get("velocity"))
                                      for j in ET.parse(URDF).findall("joint[@type='revolute']")])
        self.speeds = np.zeros(6)
        self.torques = np.zeros(6)
        self.history = deque(maxlen=5)
        self.contact_ticks = 0
        self.stage = "settle"
        self.paths = {}

    def _capture(self, action):
        d, m = self.data, self.metrics
        self.episode.frames.append(Frame(
            round(d.time, 6), self.stage, d.qpos.copy(), d.qvel.copy(), action,
            m.gap, m.depth, m.radial, m.tilt, m.left, m.right, m.slip, m.socket_force))

    def _error(self):
        """Compare actual TCP with the FK of the current target, in mm and degrees."""
        self.target.qpos[:6] = self.q
        mj.mj_fwdPosition(self.model, self.target)
        ref, actual = self.target.site("tcp"), self.data.site("tcp")
        mm = 1000 * np.linalg.norm(actual.xpos - ref.xpos)
        deg = np.degrees(np.arccos(np.clip((actual.xmat @ ref.xmat - 1) / 2, -1, 1)))
        return float(mm), float(deg)

    def _interval(self, q1, g1):
        d, m = self.data, self.metrics
        self._capture(np.r_[q1, g1])
        lower, upper = self.model.jnt_range[:6].T
        for q, g, dq in interpolate(self.q, q1, self.g, g1):
            step(self.model, d, q, g, dq)
            # mj_forward replaces actuator_force. Log the torque used to integrate.
            self.torques = np.maximum(self.torques, abs(d.actuator_force[:6]))
            # Recompute contact forces and poses at the same post-integration time.
            mj.mj_forward(self.model, d)
            m.update(d, self.stage)
            self.speeds = np.maximum(self.speeds, abs(d.qvel[:6]))
            if self.stage == "insert":
                self.contact_ticks = self.contact_ticks + 1 if m.socket_force > 0 else 0
            if m.failure:
                raise PlanError(m.failure, m.detail)
            if np.any(self.speeds > self.speed_limits) or np.any(
                    (d.qpos[:6] < lower) | (d.qpos[:6] > upper)):
                raise PlanError("path_limit", f"Actual joint limit at {d.time:.3f}s")
        self.q, self.g = q1, g1

    def _gate(self):
        """The planned time alone cannot authorize a phase transition."""
        m = self.metrics
        if self.stage == "settle":
            if m.tilt > 1 or m.gap < .080 or abs(self.data.body("peg").xpos[2]) > .0005:
                raise PlanError("unstable", "Pin did not settle on table or gripper not open")
        elif self.stage == "grasp" and not m.grip_ok:
            raise PlanError("grasp_failed", "Expected 100 ms bilateral grip within gap limits")
        elif self.stage == "lift" and m.lift < .100:
            raise PlanError("slip", "Actual pin lift below 100 mm")
        elif self.stage == "hold" and not m.held:
            raise PlanError("slip", "Pin not held for one continuous second")
        elif self.stage == "align" and not (m.radial <= .0015 and m.tilt <= 2 and m.depth < 0):
            raise PlanError("misaligned", "Pin outside insertion approach tolerance")
        elif self.stage == "insert" and not (m.inserted and m.bilateral and m.depth >= DEPTH):
            raise PlanError("jam", "Target reached without 23 mm of held insertion")
        elif self.stage == "release" and not m.released:
            raise PlanError("release_failed", "Gripper not clear of pin")
        elif self.stage == "retreat" and m.retreat < .03:
            raise PlanError("release_failed", "Insufficient gripper retreat")
        elif self.stage == "verify" and not m.success:
            raise PlanError("unseated", "Did not maintain final pose and support")

    def _stage(self):
        name = self.stage
        if name == "approach":
            xy = self.data.body("peg").xpos[:2].copy()
            self.paths = plan(self.model, self.data, xy)
        path = self.paths.get(name)
        if name == "insert":
            self.target.qpos[:6] = self.q
            mj.mj_fwdPosition(self.model, self.target)
            self.history.append((self.target.site("tcp").xpos[2], self.metrics.depth))
        if name == "retreat":
            # Insertion is depth-limited. Start the retreat from where we actually
            # stopped, blending out that small difference without a command jump.
            u = np.linspace(0, 1, len(path))[:, None]
            path = path + (self.q - path[0]) * (1 - u**3 * (10 - 15*u + 6*u**2))
            check_path(self.model, self.data, path, name)
        count = len(path) - 1 if path is not None else DWELL[name]
        initial = self.g
        for i in range(1, count + 1):
            q1 = self.q if path is None else path[i]
            u = i / count
            end = {"close": self.grip, "release": 0.0}.get(name, initial)
            self._interval(q1, initial + (end - initial) * u**2 * (3 - 2*u))
            if name == "insert":
                m = self.metrics
                if m.depth >= DEPTH:
                    break
                self.target.qpos[:6] = self.q
                mj.mj_fwdPosition(self.model, self.target)
                z = self.target.site("tcp").xpos[2]
                self.history.append((z, m.depth))
                z0, d0 = self.history[0]
                if (len(self.history) == 5 and self.contact_ticks >= 200 and
                        z0 - z >= .001 and m.depth - d0 < .0005):
                    raise PlanError("jam", "Socket contact with no insertion progress for 200 ms")
        self._gate()

    def run(self):
        report, m = self.episode.report, self.metrics
        failure = detail = None
        for self.stage in STAGES:
            start = self.data.time
            try:
                self._stage()
                mm, deg = self._error()
                if mm > 1 or deg > 1:
                    raise PlanError("misaligned", f"Stage endpoint error {mm:.3f} mm / {deg:.3f} deg")
            except PlanError as exc:
                failure, detail = exc.code, str(exc)
                mm, deg = self._error()
            report["stages"].append({
                "stage": self.stage, "start_s": round(start, 4), "end_s": round(self.data.time, 4),
                "tcp_error_mm": round(mm, 5), "angle_error_deg": round(deg, 5),
                "tip_mm": (self.data.body("peg").xpos * 1000).round(4).tolist(),
                "gap_mm": round(1000*m.gap, 4), "depth_mm": round(1000*m.depth, 4),
                "radial_mm": round(1000*m.radial, 4), "tilt_deg": round(m.tilt, 5),
                "left_N": round(m.left, 3), "right_N": round(m.right, 3),
                "socket_N": round(m.socket_force, 3),
            })
            if failure:
                break
        self._capture(None)
        report.update(success=bool(m.success and not failure), failure=failure, detail=detail,
                      duration_s=round(self.data.time, 4), last_stage=self.stage,
                      max_speed_rad_s=self.speeds.round(5).tolist(),
                      max_torque_Nm=self.torques.round(5).tolist(), metrics=m.summary())
        return self.episode


def run_episode(model, xy=CENTER, *, grip=GRIP):
    """One reset and exactly one attempt, including failed prechecks. No retries."""
    if not 0 <= grip <= 1:
        raise ValueError("Normalized gripper closure must be in [0, 1]")
    return _Rollout(model, xy, grip).run()
