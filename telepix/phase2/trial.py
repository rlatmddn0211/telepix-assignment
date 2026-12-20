"""Contact-based feasibility checks only. No dataset generation or policy training."""

from dataclasses import asdict

import mujoco as mj
import numpy as np

from ..build import HOME
from ..control import PlanError, RateLimitError, check_limits, interpolate
from ..ik import _solve
from ..robot import measure_jaws, reset, step
from .bench import HOLES, SOURCE, TARGET, TOP, make_bench


def commands(model, case, offset, aim_error=(0.0, 0.0)):
    """Feed-forward, fixed down-facing TCP. Only the initial pickup XY changes."""
    scratch = reset(model)
    x, y = SOURCE + np.array(offset) + np.array(aim_error)
    px, py = TARGET
    pickup = case.pickup + case.tcp_above_center
    seat = case.goal + case.tcp_above_center + case.release_above
    high = pickup + 64.0
    stages = [
        ("settle", 0.30, None),
        ("approach", 2.0, (x, y, high)),
        ("descend", 1.15, (x, y, pickup)),
        ("close", 0.75, None),
        ("grasp", 0.35 if case.solar else 0.65, None),
        ("lift", 1.1, (x, y, high)),
        ("hold", 1.0, None),
        ("transfer", 2.25, (px, py, high)),
        ("align", 1.05, (px, py, pickup + 5.0)),
        ("seat", 1.25, (px, py, seat)),
        ("release", 0.75 if case.solar else 1.3, None),
        ("retreat", 1.05, (px, py, high)),
        ("verify", 1.0, None),
    ]
    start = scratch.site("tcp").xpos.copy()
    if abs(model.opt.timestep - 0.001) > 1e-10:
        raise ValueError("1 kHz servo required")
    q, grip = HOME.copy(), 0.0
    for stage, duration, point in stages:
        count = round(duration * 20)
        end_grip = {"close": case.grip, "release": 0.0}.get(stage, grip)
        if point is not None:
            end = np.array(point) / 1000
            while True:
                scratch.qpos[:6] = q
                path = [q]
                for u in np.arange(1, count + 1) / count:
                    xyz = start + (end - start) * u**3 * (10 - 15 * u + 6 * u * u)
                    path.append(_solve(model, scratch, xyz, stage))
                try:
                    check_limits(model, np.asarray(path), stage)
                    break
                except RateLimitError:
                    if count >= 90:
                        raise
                    count += 2
            start = end
        else:
            path = [q] * (count + 1)
        g0 = grip
        for tick in range(1, count + 1):
            u = tick / count
            g = g0 + (end_grip - g0) * u * u * (3 - 2 * u)
            yield stage, tick == count, (q, path[tick], grip, g)
            q, grip = path[tick], g


def alignment(p, r, case):
    """Maximum center offset at the eight seating holes, or along the bore."""
    if case.solar:
        loc = HOLES - [0, 0, case.half_height]
        delta = (p[:2] - TARGET) + (loc @ r.T - loc)[:, :2]
    else:
        delta = (p[:2] - TARGET) + np.outer([8.3, 3.5], r[:2, 2])
    return float(np.max(np.linalg.norm(delta, axis=1)))


class Monitor:
    def __init__(self, model, case):
        self.m = m = model
        self.case = case
        part = m.body("part")
        if (
            m.neq != 3
            or m.joint("part_free").type[0] != mj.mjtJoint.mjJNT_FREE
            or m.joint("part_free").qposadr[0] != 14
            or m.nu != 7
            or not np.isclose(part.mass[0], case.mass_g * 0.001, rtol=1e-6, atol=0)
        ):
            raise ValueError("expected one free body and the stock hand linkages")
        self.pads = {
            m.geom(f"{s}_pad{i}").id: j for j, s in enumerate(("left", "right")) for i in (1, 2)
        }
        self.moving = set(np.where(m.geom_bodyid == part.id)[0])
        self.names = [m.geom(i).name or m.body(m.geom_bodyid[i]).name for i in range(m.ngeom)]
        self.reference = self.prev = None
        self.maxslip = self.peak = self.maxtilt = self.pen = self.maxforce = 0.0
        self.grasp = self.hold = self.stable = self.strict = self.clear = 0
        self.support = self.lifted = self.dropped = False
        self.seat_peak = 0.0
        self.wrench = np.zeros(6)

    def contact(self, d, stage):
        f = [0.0, 0.0]
        resting = landed = touch = False
        for i, c in enumerate(d.contact):
            a, b = c.geom
            self.pen = max(self.pen, -1000 * c.dist)
            other = b if a in self.moving else a if b in self.moving else None
            if other is not None:
                name = self.names[other]
                mj.mj_contactForce(self.m, d, i, self.wrench)
                force = self.wrench[0]
                if other in self.pads and stage in (
                    "close",
                    "grasp",
                    "lift",
                    "hold",
                    "transfer",
                    "align",
                    "seat",
                    "release",
                    "retreat",
                    "verify",
                ):
                    f[self.pads[other]] += max(0.0, force)
                    touch = True
                    continue
                if (
                    name == "support"
                    and not self.lifted
                    and stage in ("settle", "approach", "descend", "close", "grasp", "lift")
                ):
                    resting = True
                    continue
                if name.startswith(("land_", "rim_")) and stage in (
                    "seat",
                    "release",
                    "retreat",
                    "verify",
                ):
                    up = c.frame[2] if b in self.moving else -c.frame[2]
                    landed |= force > 0 and up > 0.9 and abs(c.pos[2] * 1e3 - TOP) < 0.2
                    continue
            raise PlanError("collision", f"{self.names[a]} / {self.names[b]} at {d.time:.3f}s")
        self.maxforce = max(self.maxforce, *f)
        if stage == "lift" and not resting:
            self.lifted = True
        self.loads = f
        self.touch = touch
        self.support = bool(landed)
        return min(f) > 0.0

    def update(self, d, stage):
        if (
            d.warning.number.any()
            or not np.isfinite(d.qpos).all()
            or not np.isfinite(d.qvel).all()
            or d.qfrc_applied.any()
            or d.xfrc_applied.any()
        ):
            raise PlanError("unstable", "warning, nonfinite state or external forces")
        p = d.body("part").xpos * 1000
        if self.prev is not None and np.max(abs(p - self.prev - d.qvel[14:17])) > 1e-5:
            raise PlanError("jump", "part discontinuity")
        self.prev = p.copy()
        if np.any(d.qpos[:6] < self.m.jnt_range[:6, 0]) or np.any(d.qpos[:6] > self.m.jnt_range[:6, 1]):
            raise PlanError("joint_limit", "actual position outside joint limits")
        r = d.body("part").xmat.reshape(3, 3)
        if stage == "settle":
            self.origin = p.copy()
        self.lift = p[2] - self.origin[2]
        self.peak = max(self.peak, self.lift)
        self.tilt = np.degrees(np.arccos(np.clip(r[2, 2], -1.0, 1.0)))
        self.maxtilt = max(self.maxtilt, self.tilt)
        tcp = d.site("tcp")
        rel = (p - 1000 * tcp.xpos) @ tcp.xmat.reshape(3, 3)
        held = self.contact(d, stage)
        if self.pen > 0.2:
            raise PlanError("penetration", f"deep contact {self.pen:.4f} mm")
        if stage == "grasp":
            self.reference = rel
            self.grasp = self.grasp + 1 if held else 0
        if stage in ("lift", "hold", "transfer", "align", "seat"):
            self.maxslip = max(self.maxslip, np.linalg.norm(rel - self.reference))
            if not held:
                raise PlanError("slip", f"lost bilateral force at {d.time:.3f}s")
            if self.maxslip > 1.0 or self.tilt > 3.0:
                raise PlanError("slip", "slip >1 mm or tilt >3 deg")
        if stage == "hold" and self.lift >= 50 and held:
            self.hold += 1
        if stage == "release":
            self.release_z = tcp.xpos[2] * 1000
        if stage in ("retreat", "verify") and self.touch:
            raise PlanError("release", "finger contact after opening")
        if stage == "verify":
            e = alignment(p, r, self.case)
            self.seat_peak = max(self.seat_peak, e)
            free = not self.touch and 1000 * tcp.xpos[2] - self.release_z >= 30
            stable = (
                free
                and self.support
                and self.tilt <= 0.5
                and abs(p[2] - self.case.goal) <= 0.1
                and e <= 0.5
            )
            self.stable += int(stable)
            self.strict += int(stable and e <= self.case.tolerance)
            self.clear += int(free)

    def boundary(self, d, stage):
        if stage == "settle" and (self.tilt > 1 or abs(self.origin[2] - self.case.pickup) > 0.1):
            raise PlanError("unstable", "failed to settle")
        if stage == "grasp" and self.grasp < 100:
            raise PlanError("no_grasp", "<100 ms continuous loaded contact")
        if stage == "hold" and self.hold != 1000:
            raise PlanError("lift", "did not maintain 50 mm clearance for a second")
        if stage == "release" and (self.touch or measure_jaws(self.m, d)[0] < 0.080):
            raise PlanError("release", "not fully open and clear")
        if stage == "verify" and self.stable != 1000:
            raise PlanError("unstable_seat", "support, pose or clearance failed")
        if stage == "verify" and self.strict != 1000:
            raise PlanError("alignment", "outside nominal center tolerance")

    def summary(self, d):
        p = d.body("part").xpos * 1000
        r = d.body("part").xmat.reshape(3, 3)
        return {
            "peak_lift_mm": self.peak,
            "max_slip_mm": self.maxslip,
            "max_tilt_deg": self.maxtilt,
            "peak_load_per_pad_N": self.maxforce,
            "max_penetration_mm": self.pen,
            "final_tilt_deg": self.tilt,
            "final_dz_mm": p[2] - self.case.goal,
            "final_error_mm": alignment(p, r, self.case),
            "hold_ms": self.hold,
            "max_verify_error_mm": self.seat_peak if self.clear else None,
            "stable_ms": self.stable,
            "strict_ms": self.strict,
            "clear_ms": self.clear,
            "supported": self.support,
            "bilateral_grasp_ms": self.grasp,
        }


def run(case, offset=(0, 0), *, meshes=True, rail_height=None, aim_error=(0.0, 0.0), verbose=False):
    model = make_bench(case, offset, meshes=meshes, rail_height=rail_height)
    d = reset(model)
    monitor = Monitor(model, case)
    report = {
        "parameters": asdict(case),
        "offset_mm": offset,
        "aim_error_mm": aim_error,
        "rail_height_mm": rail_height,
        "stages": [],
    }
    frames = []
    failure = detail = None
    stage = "init"

    def record():
        p = d.body("part").xpos * 1000
        r = d.body("part").xmat.reshape(3, 3)
        gap = measure_jaws(model, d)[0] * 1000
        frames.append(
            (
                stage,
                d.time,
                d.qpos.copy(),
                d.qvel.copy(),
                gap,
                p.copy(),
                alignment(p, r, case),
                getattr(monitor, "loads", [0.0, 0.0]),
            )
        )

    record()
    try:
        for stage, last, control in commands(model, case, offset, aim_error):
            for q, g, dq in interpolate(*control):
                step(model, d, q, g, dq)
                mj.mj_forward(model, d)
                monitor.update(d, stage)
            record()
            if last:
                _, t, _, _, gap, p, e, loads = frames[-1]
                report["stages"].append(
                    {
                        "phase": stage,
                        "t": t,
                        "gap_mm": gap,
                        "pos_mm": list(p),
                        "offset_mm": e,
                        "loads_N": loads,
                        "tilt_deg": monitor.tilt,
                    }
                )
                if verbose:
                    print(
                        stage,
                        round(t, 2),
                        np.round(p, 4),
                        np.round(loads, 3),
                        round(gap, 3),
                        round(e, 5),
                        round(monitor.tilt, 5),
                        round(monitor.maxslip, 4),
                    )
                monitor.boundary(d, stage)
    except PlanError as exc:
        failure, detail = exc.code, str(exc)
        if abs(frames[-1][1] - d.time) > 1e-8:
            record()
    report.update(
        success=failure is None and monitor.strict == 1000,
        staged=monitor.stable == 1000 and stage == "verify",
        failure=failure,
        detail=detail,
        last_stage=stage,
        duration_s=d.time,
        **monitor.summary(d),
    )
    return report, frames


def save_frames(frames, path):
    keys = ("phase", "time", "qpos", "qvel", "gap_mm", "xyz_mm", "error_mm", "loads_N")
    np.savez_compressed(path, **dict(zip(keys, map(np.asarray, zip(*frames)), strict=True)))
