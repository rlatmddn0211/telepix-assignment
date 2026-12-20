"""CP5 Recovery A, staged IK demonstrations using only ordinary simulation commands.

The fall arrest, opening and vertical clearance are independent of the object XY.
Only the teacher's horizontal correction and subsequent grasp use the privileged
workpiece pose. Each alignment start is on an ACT observation boundary.
"""
import mujoco as mj
import numpy as np

from ..control import PERIOD, STEPS
from .bench import SOLAR
from .cp5_plan import Expert, HIGH, _pose, require

QUERY_STEPS = 4
COARSE_MM = 4.0
FINE_TARGET_MM = 1.5
ALIGNED_MM = 0.2
HIGH_TOL_MM = 0.3
OPEN_MM = 85.0
ALIGN_STAGES = ("coarse", "fine")


def coarse_goal(tcp, board):
    """Retain direction while shortening the largest absolute error to 1.5 mm."""
    delta = np.asarray(board[:2]) - tcp[:2]
    largest = np.max(np.abs(delta))
    require(np.isfinite(largest), "alignment", "Non-finite displacement")
    if largest <= COARSE_MM:
        return None
    return np.asarray(board[:2]) - delta * (FINE_TARGET_MM / largest)


def check_clearance(rows):
    require(np.all(np.abs(rows[:, 11] - HIGH) <= HIGH_TOL_MM),
            "clearance", "Height outside horizontal correction band")
    require(np.all(rows[:, 1] >= OPEN_MM),
            "clearance", "Insufficient measured opening")


def check_center(rows):
    worst = float(np.abs(rows[:, 12:14] - rows[:, 9:11]).max())
    require(worst <= ALIGNED_MM, "alignment", "XY tracking outside descent band")
    return worst


class StagedExpert(Expert):
    """Execute A1 braking, A2 clearance, A3 alignment and A4 gated pickup."""

    def __init__(self, sim):
        super().__init__(sim, "A")
        self.metrics.update(max_descend_xy_mm=0., max_align_z_error_mm=0.)

    def send(self, stage, command):
        super().send(stage, command)
        if stage in ALIGN_STAGES:
            rows = np.asarray(self.sim.telemetry[-STEPS:])
            require(not rows[:, 16].any() and np.all(rows[:, 15] > 0),
                    "contact", "Contact or loss of support during alignment")
            check_clearance(rows)
            dz = float(np.abs(rows[:, 11] - HIGH).max())
            self.metrics["max_align_z_error_mm"] = max(self.metrics["max_align_z_error_mm"], dz)
        if stage == "descend":
            worst = check_center(np.asarray(self.sim.telemetry[-STEPS:]))
            self.metrics["max_descend_xy_mm"] = max(self.metrics["max_descend_xy_mm"], worst)

    def _settle(self, phase):
        # At least one full command at rest and no stale queued motion when
        # the next stage starts. A new query is possible every four commands.
        count = QUERY_STEPS - len(self.commands) % QUERY_STEPS
        self.hold(phase, count * PERIOD)
        require(self.sim.ms - self.start_ms == len(self.commands)*STEPS
                and not len(self.commands) % QUERY_STEPS, "timing", "Missed ACT query")
        row = self.sim.judge.telemetry()
        check_clearance(row[None, :])
        return row

    def clearance(self):
        """A2. Reopen and raise at the current commanded XY after A1."""
        require(self.metrics.get("brake_end_ms") == self.sim.ms,
                "timing", "Clearance requires braking first")
        if self.current[6] > 0:
            self.hold("reopen", .15, 0.)
        self.scratch.qpos[:6] = self.current[:6]
        mj.mj_fwdPosition(self.sim.model, self.scratch)
        tcp, _ = _pose(self.scratch)
        self.move("clear", [*tcp[:2], HIGH], max(.45, 1.1*np.sqrt(abs(HIGH - tcp[2])/64)))
        row = self._settle("clear")
        delta = row[12:14] - row[9:11]
        self.metrics.update(align_start_ms=self.sim.ms, align_delta_mm=delta.tolist(),
                            align_gap_mm=float(row[1]), align_tcp_mm=row[9:12].tolist())
        return row

    def center(self):
        """A3a/b. Remeasure after each motion, rejecting an incomplete stage."""
        require(self.metrics.get("align_start_ms") == self.sim.ms,
                "timing", "Alignment requires clearance first")
        row = self.sim.judge.telemetry()
        check_clearance(row[None, :])
        goal = coarse_goal(row[9:11], row[12:14])
        if goal is not None:
            self.move("coarse", [*goal, HIGH], .40)
            row = self._settle("coarse")
        delta = row[12:14] - row[9:11]
        require(np.max(np.abs(delta)) <= COARSE_MM, "alignment", "Coarse stage incomplete")
        self.metrics.update(fine_start_ms=self.sim.ms, fine_delta_mm=delta.tolist(),
                            used_coarse=goal is not None)
        self.move("fine", [*row[12:14], HIGH], .35)
        row = self._settle("fine")
        # Require a full physical command of alignment before sending any descent.
        check_center(np.asarray(self.sim.telemetry[-STEPS:]))
        self.metrics.update(descend_start_ms=self.sim.ms,
                            descend_delta_mm=(row[12:14]-row[9:11]).tolist())
        return row

    def pickup(self):
        self.clearance()
        row = self.center()
        pick = row[14] + SOLAR.tcp_above_center
        self.move("descend", [*row[12:14], pick], 1.15)
        row = self.sim.judge.telemetry()
        self.metrics.update(preclose_gap_mm=float(row[1]),
                            preclose_offset_mm=(row[9:12]-row[12:15]).tolist())
        require(row[1] > 83 + 2*abs(row[9]-row[12]), "clearance", "Insufficient lateral gap")
        self.hold("close", .75, SOLAR.grip)
        self.hold("grasp", .35)

