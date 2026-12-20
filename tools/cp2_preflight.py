"""CP2 design probes only. No training data, policy, insertion run or changes to CP1."""

import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from telepix.build import HOME, MODEL
from telepix.robot import HAND_START, command, load_model, measure_jaws, reset, step

DOWN = np.diag([1.0, -1.0, -1.0])
PERIOD = 0.05
PICK_Z = 0.04216


def response(model, mode):
    """Compare against the same continuous arm reference, including the return strokes."""
    dt = model.opt.timestep
    data, ref = reset(model), reset(model)
    stride = round(PERIOD / dt)
    peak = 0.0
    for k in range(round(HAND_START / dt)):
        if k % stride == 0:
            start = command(k * dt)[0]
            rate = (command(k * dt + PERIOD)[0] - start) / PERIOD
        if mode == "hold":
            step(model, data, start, 0)
        elif mode == "linear":
            step(model, data, start + (k % stride) * dt * rate, 0, rate)
        else:
            step(model, data, *command(k * dt))
        ref.qpos[:6] = command((k + 1) * dt)[0]
        mj.mj_fwdPosition(model, ref)
        mj.mj_fwdPosition(model, data)
        peak = max(peak, np.linalg.norm(data.site("tcp").xpos - ref.site("tcp").xpos))
        if data.ncon or data.warning.number.any():
            raise RuntimeError(mode)
    return round(float(1000 * peak), 4)


def path_probe(model):
    """Check that the contact detector can reject a path with two clear endpoints."""
    data = reset(model)
    end = np.deg2rad([-55, 50.8, 88.3, 152.3, -48.8, -58.4])
    hits = []
    for i in range(101):
        data.qpos[:6] = HOME + (end - HOME) * (i / 100)
        mj.mj_forward(model, data)
        if data.ncon:
            hits.append(i)
    if not hits or 0 in hits or 100 in hits:
        raise RuntimeError("Expected an interior collision with clear endpoints")
    return {"first_contact_percent": min(hits), "last_contact_percent": max(hits)}


def solve(model, scratch, target):
    """Local damped IK for small steps from the elbow-up home configuration."""
    jac = np.empty((6, model.nv))
    limits = model.jnt_range[:6]
    for _ in range(20):
        mj.mj_forward(model, scratch)
        tcp = scratch.site("tcp")
        r = tcp.xmat.reshape(3, 3)
        delta = target - tcp.xpos
        # This local angular residual assumes we are near the target orientation.
        if np.trace(r.T @ DOWN) <= 1:
            raise ValueError("Outside local IK region")
        rot = np.cross(r.T, DOWN.T).sum(axis=0) / 2
        if np.linalg.norm(delta) < 1e-6 and np.linalg.norm(rot) < 1e-5:
            if scratch.ncon:
                raise ValueError("Contact on CP1 workbench")
            return scratch.qpos[:6].copy()
        mj.mj_jacSite(model, scratch, jac[:3], jac[3:], tcp.id)
        jac[3:] *= 0.15
        j = jac[:, :6]
        dq = j.T @ np.linalg.solve(j @ j.T + 1e-6 * np.eye(6), np.r_[delta, 0.15 * rot])
        scratch.qpos[:6] += dq / max(1, np.max(abs(dq)) / 0.1)
        if np.any(abs(scratch.qpos[:6] - limits.mean(axis=1)) > np.ptp(limits, axis=1) / 2 - 0.05):
            raise ValueError("Joint limit margin")
    raise ValueError(f"Failed at {target}")


def replay(model, path, xyz, x, y):
    """No pin, no socket. Check actual unloaded dynamics at each millisecond."""
    data = reset(model)
    dt = model.opt.timestep
    steps = round(PERIOD / dt)
    speed = track = 0.0
    for start, end, a, b in zip(path[:-1], path[1:], xyz[:-1], xyz[1:], strict=True):
        rate = (end - start) / PERIOD
        for k in range(steps):
            step(model, data, start + k * dt * rate, 0.0, rate)
            mj.mj_fwdPosition(model, data)
            if data.ncon or data.warning.number.any():
                raise RuntimeError(f"Open-jaw replay failed at {data.time}")
            speed = max(speed, np.max(abs(data.qvel[:6])))
            ref = a + (b - a) * ((k + 1) / steps)
            track = max(track, np.linalg.norm(data.site("tcp").xpos - ref))
    return {"x_mm": round(1000 * x), "y_mm": round(1000 * y),
            "steps": (len(path) - 1) * steps, "peak_TCP_mm": round(float(track * 1000), 4),
            "peak_rad_s": round(float(speed), 4)}


def workspace(model):
    """Sample nominal 20 Hz waypoints with open jaws, no held object or socket."""
    max_speed = np.zeros(6)
    max_accel = np.zeros(6)
    count = 0
    trials = []
    for i, x in enumerate(np.linspace(0.54, 0.66, 5)):
        for j, y in enumerate(np.linspace(-0.19, -0.09, 5)):
            d = reset(model)
            last = d.site("tcp").xpos.copy()
            path = [HOME]
            xyz = [last]
            high = PICK_Z + 0.102
            for position, seconds in [
                ((x, y, high), 2.0), ((x, y, PICK_Z), 1.2), ((x, y, high), 1.2),
                ((0.60, 0.14, high), 2.4), ((0.60, 0.14, PICK_Z + 0.038), 1.0),
                ((0.60, 0.14, PICK_Z + 0.005), 1.65), ((0.60, 0.14, high), 1.1),
            ]:
                end = np.array(position)
                n = round(seconds / PERIOD)
                for t in np.arange(1, n + 1) / n:
                    point = last + (end - last) * (10*t**3 - 15*t**4 + 6*t**5)
                    xyz.append(point)
                    path.append(solve(model, d, point))
                last = end
            if (i, j) == (2, 2) or (i in (0, 4) and j in (0, 4)):
                trials.append(replay(model, path, xyz, x, y))
            velocity = np.diff(path, axis=0) / PERIOD
            max_speed = np.maximum(max_speed, np.max(abs(velocity), axis=0))
            max_accel = np.maximum(max_accel, np.max(abs(np.diff(velocity, axis=0)) / PERIOD, axis=0))
            count += len(velocity)
    return {"placements": 25, "ik_targets": count, "target_contacts": 0, "unloaded_replays": trials,
            "max_joint_speed_rad_s": max_speed.round(4).tolist(),
            "max_joint_accel_rad_s2": max_accel.round(4).tolist()}

def grip_model():
    """Append a free test pin in memory. No socket or manipulation sequence."""
    root = ET.parse(MODEL).getroot()
    for mesh in root.findall("asset/mesh"):
        mesh.set("file", str(MODEL.parent / mesh.get("file")))
    root.remove(root.find("keyframe"))
    body = ET.SubElement(root.find("worldbody"), "body", name="peg", pos=".6 -.14 .0001")
    ET.SubElement(body, "freejoint")
    ET.SubElement(body, "geom", name="stem", type="cylinder", size=".014 .012",
                  pos="0 0 .012", mass=".02", priority="1", solref=".004 1",
                  solimp=".95 .99 .001", friction=".7 .005 .0001")
    ET.SubElement(body, "geom", name="handle", type="cylinder", size=".023 .022",
                  pos="0 0 .046", mass=".08", friction=".7 .005 .0001")
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def static_grip(model, closure):
    data = mj.MjData(model)
    data.qpos[:6] = HOME
    q = solve(model, data, np.array([0.60, -0.14, PICK_Z]))
    normal = []
    force = np.zeros(6)
    sides = {"left_pad1": 0, "left_pad2": 0, "right_pad1": 1, "right_pad2": 1}
    for k in range(1500):
        u = np.clip((k - 300) / 700, 0, 1)
        step(model, data, q, closure * u**2 * (3 - 2*u))
        loads = np.zeros(2)
        for i, contact in enumerate(data.contact):
            names = {model.geom(g).name for g in contact.geom}
            if names == {"stem", "worktop"}:
                continue
            if "handle" not in names or not names.intersection(sides):
                raise ValueError(f"Unexpected contact: {names}")
            mj.mj_contactForce(model, data, i, force)
            loads[sides[next(iter(names.intersection(sides)))]] += force[0]
        if k >= 1400:
            normal.append(loads)
    mj.mj_forward(model, data)
    gap, center = measure_jaws(model, data)
    if data.warning.number.any():
        raise RuntimeError("MuJoCo warning")
    return {"command": closure, "measured_gap_mm": round(gap * 1000, 3),
            "pad_center_z_mm": round(float(center[2] * 1000), 3),
            "min_normal_per_side_N": np.min(normal, axis=0).round(3).tolist(),
            "mean_normal_per_side_N": np.mean(normal, axis=0).round(3).tolist(),
            "tip_z_mm": round(float(data.body("peg").xpos[2] * 1000), 3)}


def main():
    model = load_model()
    pin = grip_model()
    report = {
        "mujoco": mj.__version__,
        "cp1_peak_tcp_error_mm": {mode: response(model, mode) for mode in ("native", "hold", "linear")},
        "interior_collision": path_probe(model),
        "open_hand_kinematics": workspace(model),
        "stationary_pin": [static_grip(pin, c) for c in (0.4745, 0.50, 0.52, 0.54)],
    }
    out = Path("outputs/cp2_preflight.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
