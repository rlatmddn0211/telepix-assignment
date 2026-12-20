"""Check the A0912 chain against the original URDF without using the MJCF builder."""

from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np


def _rotation(axis, angle):
    """Rodrigues rotation for a URDF joint axis in the joint's local frame."""
    x, y, z = axis / np.linalg.norm(axis)
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)


def _urdf_fk(joints, q):
    position, rotation = np.zeros(3), np.eye(3)
    for joint, angle in zip(joints, q, strict=True):
        origin = joint.find("origin")
        position += rotation @ np.fromstring(origin.attrib["xyz"], sep=" ")
        # URDF roll, pitch, yaw describe fixed-axis rotations Rz @ Ry @ Rx.
        rpy = np.fromstring(origin.attrib["rpy"], sep=" ")
        for axis, theta in zip(np.eye(3)[::-1], rpy[::-1], strict=True):
            rotation = rotation @ _rotation(axis, theta)
        axis = np.fromstring(joint.find("axis").attrib["xyz"], sep=" ")
        rotation = rotation @ _rotation(axis, angle)
    return position, rotation


def _check_limits(model, joint):
    name = joint.attrib["name"]
    limits = joint.find("limit").attrib
    bounds = [float(limits["lower"]), float(limits["upper"])]
    effort = float(limits["effort"])
    hinge, drive = model.joint(name), model.actuator(name)
    if hinge.type[0] != mj.mjtJoint.mjJNT_HINGE or not hinge.limited[0]:
        raise AssertionError(f"{name} must be a limited hinge")
    if (drive.trntype[0] != mj.mjtTrn.mjTRN_JOINT or drive.trnid[0] != hinge.id
            or drive.gear[0] != 1):
        raise AssertionError(f"{name} must drive its own joint at unit gear")
    if not (drive.ctrllimited[0] and drive.forcelimited[0]):
        raise AssertionError(f"{name} actuator control and effort limits must be enabled")
    for label, actual, expected in (
        ("joint range", hinge.range, bounds),
        ("control range", drive.ctrlrange, bounds),
        ("torque range", drive.forcerange, [-effort, effort]),
    ):
        np.testing.assert_allclose(
            actual, expected, atol=1e-8, rtol=0, err_msg=f"{name} {label} differs from URDF"
        )
    return bounds


def check_kinematics(model: mj.MjModel, urdf: Path) -> dict:
    """Validate six arm drives and FK at zero, nominal and 16 repeatable random poses."""
    root = ET.parse(urdf)
    names = [f"joint_{i}" for i in range(1, 7)]
    joints = [root.find(f"joint[@name='{name}']") for name in names]
    lower, upper = np.array([_check_limits(model, joint) for joint in joints]).T
    nominal = np.deg2rad([-17, 20, 105, 180, -55, -17])
    random = np.random.default_rng(912).uniform(lower, upper, (16, 6))
    poses = np.vstack((np.zeros(6), nominal, random))
    data = mj.MjData(model)
    metrics = {"poses": len(poses), "joints_checked": len(joints)}
    for i, q in enumerate(poses):
        for name, value in zip(names, q, strict=True):
            data.joint(name).qpos[0] = value
        # FK only. Random poses may be in collision and are never commanded.
        mj.mj_forward(model, data)
        pos, rot = _urdf_fk(joints, q)
        for label, frame, target in (
            ("flange", data.body("link_6"), pos),
            ("tcp", data.site("tcp"), pos + 0.1558 * rot[:, 2]),
        ):
            distance = 1000 * np.linalg.norm(frame.xpos - target)
            relative = rot.T @ frame.xmat.reshape(3, 3)
            angle = np.degrees(np.arccos(np.clip((relative.trace() - 1) / 2, -1, 1)))
            if not (distance <= 1 and angle <= 0.5):
                raise AssertionError(
                    f"{label} FK mismatch at pose {i}: {distance:.6g} mm, {angle:.6g} deg"
                )
            for unit, error in (("mm", distance), ("deg", angle)):
                key = f"{label}_max_error_{unit}"
                metrics[key] = max(metrics.get(key, 0.0), float(error))
    return metrics
