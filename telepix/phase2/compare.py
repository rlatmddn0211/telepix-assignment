"""Physical dimensions in mm for the static inspection bench, independent of rendering."""

import xml.etree.ElementTree as ET
from itertools import product

import mujoco as mj
import numpy as np

from ..build import HOME, URDF
from ..kinematics_check import check_kinematics
from ..robot import measure_jaws, reset, step
from .scene import (
    base_tree,
    compile_scene,
    display_geometry,
    inspection_model,
    open_state,
)

_SIGNS = np.array(list(product((-1.0, 1.0), repeat=3)))
_CHECK_MM = {
    "solar_pcb": (83.0, 100.0, None),
    "inhibit_pin": (5.4, 5.4, 20.6),
    "end_cap": (105.6, 105.6, None),
    "card_wedge": (72.8, 6.4, 2.0),
    "card": (99.8, None, None),
    "frame_y": (83.0, 99.5, 11.5),
}


def jaw_geometry(model, data):
    """Frame is centered between pads. +X closes across width and +Z points upward."""
    tcp = data.site("tcp")
    tcp_axes = tcp.xmat.reshape(3, 3)
    axes = tcp_axes * [1, -1, -1]
    gap, center = measure_jaws(model, data)
    corners = {}
    for side in ("left", "right"):
        for index in (1, 2):
            name = f"{side}_pad{index}"
            geom = data.geom(name)
            world = (_SIGNS * model.geom_size[geom.id]) @ geom.xmat.reshape(3, 3).T + geom.xpos
            corners[name] = (world - center) @ axes * 1000
    pads = np.vstack(list(corners.values()))
    return {
        "inner_mm": gap * 1000,
        "outer_mm": float(np.ptp(pads[:, 0])),
        "pad_center_in_tcp_mm": ((center - tcp.xpos) @ tcp_axes * 1000).tolist(),
        "origin_world_m": center.tolist(),
        "axes_world": axes.tolist(),
        "corners_mm": {key: coords.tolist() for key, coords in corners.items()},
        "range_mm": [pads.min(0).tolist(), pads.max(0).tolist()],
    }


def obstacle_test(jaw, offset_mm):
    """Known, synthetic wall outside the right pad. A scratch state is never integrated."""
    root = base_tree()
    axes = np.asarray(jaw["axes_world"])
    point = np.array(jaw["origin_world_m"])
    point += axes[:, 0] * (jaw["range_mm"][1][0] + offset_mm + 1.0) / 1000
    q = np.empty(4)
    mj.mju_mat2Quat(q, axes.ravel())
    ET.SubElement(
        root.find("worldbody"),
        "geom",
        name="probe",
        type="box",
        pos=" ".join(map(str, point)),
        quat=" ".join(map(str, q)),
        size=".001 .005 .01",
    )
    m = compile_scene(root)
    # Copy the free-open reference pose without ever integrating through an obstacle.
    d = reset(m)
    ref = open_state(compile_scene(base_tree()))
    d.qpos[:] = ref.qpos
    mj.mj_forward(m, d)
    hit = []
    for c in d.contact:
        names = [m.geom(i).name for i in c.geom]
        if "probe" in names and any(n.startswith("right_pad") for n in names):
            hit.append(float(c.dist * 1000))
    return {"offset_mm": offset_mm, "blocked": bool(hit), "min_contact_mm": min(hit, default=None)}


def reference():
    """Verify the fresh bench and its jaw position before introducing CAD meshes."""
    model = compile_scene(base_tree())
    if (model.nq, model.nv, model.nu, model.neq) != (14, 14, 7, 3):
        raise ValueError("unexpected changes to robot state or actuators")
    for i in range(6):
        name = f"joint_{i + 1}"
        if (model.joint(name).qposadr[0], model.joint(name).dofadr[0], model.actuator(name).id) != (
            i,
            i,
            i,
        ):
            raise ValueError("wrong actuator order")
    if model.actuator("fingers_actuator").id != 6:
        raise ValueError("wrong gripper actuator")
    np.testing.assert_allclose(model.opt.timestep, 0.001)
    np.testing.assert_allclose(model.opt.gravity, [0.0, 0.0, -9.81])
    initial = reset(model)
    np.testing.assert_array_equal(initial.qpos[:6], HOME)
    table = model.geom("worktop")
    np.testing.assert_allclose(table.pos[2] + table.size[2], 0.0, atol=1e-8)
    if initial.ncon or initial.warning.number.any():
        raise ValueError("unexpected contact or warning at home")
    if {model.body(i).name for i in range(model.nbody)} & {"peg", "socket"}:
        raise ValueError("old task present")
    jaw = jaw_geometry(model, open_state(model))
    np.testing.assert_allclose([jaw["inner_mm"], jaw["outer_mm"]], [85.121, 101.140], rtol=0, atol=0.1)
    blocked, clear = [obstacle_test(jaw, x) for x in (-0.5, 0.5)]
    if not blocked["blocked"] or clear["blocked"]:
        raise ValueError("obstacle probe failed")
    return {"kinematics": check_kinematics(model, URDF), "jaws": jaw, "probe": [blocked, clear]}


def sweep(model, width_mm):
    """No candidate in the scene. The last open sample precedes nominal surface contact."""
    data = open_state(model)
    before = None
    for i in range(2200):
        step(model, data, HOME, min(1.0, (i + 1) / 1200))
        mj.mj_forward(model, data)
        if measure_jaws(model, data)[0] * 1000 <= width_mm:
            break
        before = jaw_geometry(model, data)
    else:
        raise ValueError("closure sweep did not cross requested width")
    for _ in range(1200):
        step(model, data, HOME, 0.0)
    mj.mj_forward(model, data)
    if data.warning.number.any():
        raise ValueError("invalid unloaded sweep")
    return before, jaw_geometry(model, data)


def band_limits(points, faces, jaw, yaw=0.0):
    """X support inside the Y span of the actual pads, integrating over the full part height.

    Clipping projected triangle edges handles pads which cover only part of a long edge.
    This is a conservative entry check with parallel jaws, not a contact simulation.
    """
    a = np.radians(yaw)
    xy = points[:, :2] @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    low, high = np.array(jaw["range_mm"])[:, 1]
    xs = [xy[(xy[:, 1] >= low) & (xy[:, 1] <= high), 0]]
    for k in range(3):
        p, q = xy[faces[:, k]], xy[faces[:, (k + 1) % 3]]
        for y in (low, high):
            use = (p[:, 1] < y) != (q[:, 1] < y)
            origin, delta = p[use], q[use] - p[use]
            xs.append(origin[:, 0] + (y - origin[:, 1]) * delta[:, 0] / delta[:, 1])
    poly = np.concatenate(xs)
    if not poly.size:
        raise ValueError("no part in pad band")
    return float(poly.min()), float(poly.max())


def clearance(limits, gap_mm, offset_mm=0.0):
    left = gap_mm / 2 + limits[0] + offset_mm
    right = gap_mm / 2 - limits[1] - offset_mm
    return {
        "offset_mm": offset_mm,
        "left_mm": left,
        "right_mm": right,
        "status": "clear" if min(left, right) > 0 else "blocked",
    }


def verify_geometry(name, points, spec):
    actual = np.ptp(points, axis=0)
    expected = _CHECK_MM[name]
    if not np.isfinite(points).all() or np.any(actual <= 0):
        raise ValueError("invalid coordinates")
    np.testing.assert_allclose(points.max(0) + points.min(0), 0.0, rtol=0, atol=0.01)
    np.testing.assert_allclose(actual, spec["size_mm"], rtol=0, atol=0.01)
    for a, b in zip(actual, expected):
        if b is not None:
            np.testing.assert_allclose(a, b, rtol=0, atol=0.1 if name == "frame_y" else 0.01)
    return actual.tolist()


def inspect_part(name, jaw):
    # The rendering is an exploded view. The orthographic comparison below
    # instead centers the CAD at the measured pad midpoint.
    axes = np.asarray(jaw["axes_world"])
    pos = np.asarray(jaw["origin_world_m"]) - 0.051 * axes[:, 2]
    model, spec = inspection_model(name, pos, axes)
    data = open_state(model)
    points, faces = display_geometry(model, data)
    dims = verify_geometry(name, points, spec)
    limits = band_limits(points, faces, jaw)
    nominal = clearance(limits, jaw["inner_mm"])
    yaw = {}
    for angle in (0, 1, 5, 90):
        span = band_limits(points, faces, jaw, angle)
        yaw[str(angle)] = {"limits_mm": span, **clearance(span, jaw["inner_mm"])}
    before, reopened = sweep(compile_scene(base_tree()), 2 * max(abs(x) for x in limits))
    np.testing.assert_allclose(reopened["inner_mm"], jaw["inner_mm"], atol=0.1, rtol=0)
    measurements = {
        "part": name,
        "source": spec,
        "size_mm": dims,
        "jaws": jaw,
        "entry_band_mm": limits,
        "centered": nominal,
        "offsets": [
            clearance(limits, jaw["inner_mm"], x) for x in (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5)
        ],
        "yaw_degrees": yaw,
        "unloaded_last_before_contact": before,
        "unloaded_reopened": reopened,
        "fully_assembled_geometry": "unknown",
        "grasp": "unknown",
        "seat": "unknown",
        "release": "unknown",
        "display_offset_local_mm": [0.0, 0.0, -51.0],
        "scope": "Projected mesh vs pad band only. No mating body, retaining force or dynamics.",
    }
    return measurements, (points, faces), (model, data)
