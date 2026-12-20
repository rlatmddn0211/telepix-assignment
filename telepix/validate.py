"""Executable acceptance tests for the assembled MJCF. Any failure exits nonzero."""

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from .build import HOME, URDF
from .kinematics_check import check_kinematics
from .robot import DURATION, command, load_model, measure_jaws, reset, step


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def check_contacts(model):
    """Positive controls in scratch data only. Never integrate a penetrating pose."""
    data = reset(model)
    require(data.ncon == 0, "Unexpected contact at home")
    for pose, expected in [
        ([0, 30, 112, 180, -38, 0], "right_pad1"),
        ([0, 100, 20, 0, 0, 0], "collision_A0912_4_0"),
    ]:
        data.qpos[:6] = np.deg2rad(pose)
        mj.mj_forward(model, data)
        pairs = [{model.geom(i).name for i in c.geom} for c in data.contact]
        require({"worktop", expected} in pairs, f"Missing worktop collision with {expected}")
    return {"home_contacts": 0, "arm_table_detected": True, "pad_table_detected": True}


def check_tool(model):
    data = reset(model)
    flange = data.body("link_6")
    axis = flange.xmat.reshape(3, 3)[:, 2]

    def axial_positions(geom_id):
        mesh = model.mesh(model.geom_dataid[geom_id])
        first = mesh.vertadr[0]
        vertices = model.mesh_vert[first:first + mesh.vertnum[0]]
        world = vertices @ data.geom_xmat[geom_id].reshape(3, 3).T + data.geom_xpos[geom_id]
        return (world - flange.xpos) @ axis

    end = axial_positions(model.geom("visual_A0912_6_0").id).max()
    start = axial_positions(model.body("base_mount").geomadr[0]).min()
    require(max(abs(start), abs(end)) < 0.0001, "Mount or flange face is off its mating plane")

    # An unloaded reference for the proposed 46 mm handle, not a grasp test.
    closure = 0.4745
    for _ in range(round(2.5 / model.opt.timestep)):
        step(model, data, HOME, closure)
    mj.mj_forward(model, data)
    gap, center = measure_jaws(model, data)
    tcp = data.site("tcp")
    offset = tcp.xmat.reshape(3, 3).T @ (center - tcp.xpos)
    require(data.ncon == 0 and abs(gap - 0.046) < 0.0005, "Intermediate opening failed")
    require(np.linalg.norm(offset[:2]) < 0.0005, "Pads off the tool axis")
    return {"mount_separation_mm": float(start - end) * 1000, "closure": closure,
            "unloaded_gap_mm": gap * 1000, "pad_center_in_tcp_mm": (1000 * offset).round(5).tolist()}


def check_hold(model):
    data = reset(model)
    np.testing.assert_allclose(model.opt.gravity, [0, 0, -9.81])
    require(np.linalg.norm(data.qfrc_bias[:6]) > 1, "Missing gravity load")
    start = data.site("tcp").xpos.copy()
    drift = 0.0
    for _ in range(round(5 / model.opt.timestep)):
        step(model, data, HOME, 0)
        drift = max(drift, np.linalg.norm(data.site("tcp").xpos - start) * 1000)
        require(data.ncon == 0, "Unexpected contact during hold")
    require(abs(data.time - 5) < 1e-6 and not data.warning.number.any(), "Unstable hold")
    require(drift < 1 and np.max(np.abs(data.qvel[:6])) < 0.001, "Drift at rest")
    require(np.max(np.abs(data.actuator_force[:6])) > 1, "Arm is not supporting its weight")
    return {"duration_s": 5, "max_tcp_drift_mm": drift,
            "holding_torques_Nm": data.actuator_force[:6].round(5).tolist()}


def check_motion(model):
    dt = model.opt.timestep
    data = reset(model)
    source = ET.parse(URDF).findall("joint[@type='revolute']")
    vmax = np.array([float(j.find("limit").get("velocity")) for j in source])
    err, vel, torque = np.zeros((3, 6))
    settled = []
    jaws = {}
    penetration = 0.0
    for k in range(round(DURATION / dt)):
        target, closure, rate = command(k * dt)
        step(model, data, target, closure, rate)
        error = np.rad2deg(abs(data.qpos[:6] - target))
        err = np.maximum(err, error)
        vel = np.maximum(vel, abs(data.qvel[:6]))
        torque = np.maximum(torque, abs(data.actuator_force[:6]))
        lower, upper = model.jnt_range[:6].T
        require(np.all((lower <= data.qpos[:6]) & (data.qpos[:6] <= upper)), "Arm beyond limits")
        for contact in data.contact:
            names = sorted(model.geom(i).name for i in contact.geom)
            require(names[0].startswith("left_pad") and names[1].startswith("right_pad"),
                    f"Unexpected collision at {data.time:.3f} s: {names}")
            penetration = max(penetration, -contact.dist * 1000)

        # FK fields from mj_step describe the state at the start of this step.
        if (k + 1) % round(1 / dt) == 0 and 2 <= round(data.time) <= 13:
            settled.append(float(np.max(error)))
        for t, key in ((0.9, "open"), (15, "closed"), (17.9, "reopened")):
            if k == round(t / dt):
                gap, center = measure_jaws(model, data)
                tcp = data.site("tcp")
                offset = tcp.xmat.reshape(3, 3).T @ (center - tcp.xpos)
                np.testing.assert_allclose(tcp.xpos, data.site("pinch").xpos, atol=1e-8)
                require(np.linalg.norm(offset[:2]) < 0.001 and abs(offset[2]) < 0.02,
                        "Nominal TCP outside expected pad region")
                jaws[key] = {"signed_gap_mm": gap * 1000,
                             "pad_center_in_tcp_mm": (offset * 1000).round(5).tolist()}

    require(abs(data.time - DURATION) < 1e-6 and not data.warning.number.any(), "Unstable simulation")
    require(np.all(vel < vmax) and np.all(vel > 0.1), "Speed limit or unmoving joint")
    require(np.all(torque <= model.actuator_forcerange[:6, 1] + 1e-6), "Torque limit exceeded")
    require(len(settled) == 12 and max(settled) < 0.05, "Joint did not settle")
    require(max(err) < 0.5, "Tracking error above 0.5 deg")
    for key in ("open", "reopened"):
        require(abs(jaws[key]["signed_gap_mm"] - 85) < 1, f"Incorrect opening: {key}")
    require(abs(jaws["closed"]["signed_gap_mm"]) < 0.2, "Jaws did not close")
    require(0 < penetration < 0.2, "Pad contact missing or excessive penetration")
    return {
        "duration_s": DURATION, "max_tracking_error_deg": err.round(6).tolist(),
        "max_settled_error_deg": max(settled), "peak_speed_rad_s": vel.round(5).tolist(),
        "peak_torque_Nm": torque.round(5).tolist(), "jaws": jaws,
        "max_pad_contact_penetration_mm": penetration, "unexpected_contacts": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/checks.json"))
    args = parser.parse_args()
    model = load_model()
    require(model.nu == 7 and model.neq == 3, "Check finger linkage and actuators")
    report = {
        "mujoco": mj.__version__, "timestep_s": model.opt.timestep,
        "kinematics": check_kinematics(model, URDF),
        "tool": check_tool(model),
        "contact_probes": check_contacts(model),
        "gravity_hold": check_hold(model),
        "motion": check_motion(model),
        "result": "PASS",
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    result = json.dumps(report, indent=2, allow_nan=False)
    args.output.write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
