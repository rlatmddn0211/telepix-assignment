"""Phase 2 static inspection. Keep the Phase 1 robot/bench XML immutable."""

import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np

from ..build import ASSETS, HOME, MODEL
from ..robot import reset, step

MESHES = ASSETS / "vendor" / "oresat"
MANIFEST = ASSETS / "oresat" / "parts.json"
# Only dimensional references, never the source of generated geometry.
PARTS = ("solar_pcb", "inhibit_pin", "end_cap", "card_wedge", "card")
REFERENCE = "frame_y"


def base_tree():
    if not MODEL.is_file():
        raise FileNotFoundError("Generate the base model with python -m telepix.build")
    root = ET.parse(MODEL).getroot()
    root.find("compiler").set("meshdir", str(MODEL.parent.resolve()))
    return root


def compile_scene(root):
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def hash_file(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def part_spec(name):
    if name == "inhibit_clamp":
        spec = json.loads(MANIFEST.with_name("inhibit_clamp.json").read_text(encoding="utf-8"))
    elif name in (*PARTS, REFERENCE):
        spec = json.loads(MANIFEST.read_text(encoding="utf-8"))[name]
    else:
        raise ValueError(f"unknown part {name}")
    if spec.get("obj_unit") != "m":
        raise ValueError(f"{name} OBJ must be explicitly measured in metres")
    path = MESHES / (name + ".obj")
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing. Run tools/phase2_cad.py first")
    if hash_file(path) != spec["obj_sha256"]:
        raise ValueError(f"{name} OBJ hash mismatch")
    return spec


def _numbers(vec):
    return " ".join(f"{v:.12g}" for v in vec)


def inspection_model(name, center, axes):
    """Separated display view of a part. It adds no dynamics or grasp constraints."""
    spec = part_spec(name)
    root = base_tree()
    mesh = MESHES / (name + ".obj")
    ET.SubElement(
        root.find("asset"),
        "mesh",
        name="candidate_mesh",
        file=str(mesh),
        scale="1 1 1",
        inertia="convex",
    )
    quaternion = np.empty(4)
    mj.mju_mat2Quat(quaternion, np.ascontiguousarray(axes).ravel())
    part = ET.SubElement(
        root.find("worldbody"), "body", name="candidate", pos=_numbers(center), quat=_numbers(quaternion)
    )
    color = ".1 .54 .48 1" if name != REFERENCE else ".94 .68 .30 1"
    ET.SubElement(
        part,
        "geom",
        name="candidate_surface",
        type="mesh",
        mesh="candidate_mesh",
        mass="0",
        contype="0",
        conaffinity="0",
        rgba=color,
        group="2",
    )
    # Same camera distance across parts. No rendered image is used to measure dimensions.
    focus = center + np.array([0.0, 0.0, 0.04])
    back = np.array([0.45, -0.84, 0.53])
    back /= np.linalg.norm(back)
    right = np.cross([0, 0, 1], back)
    right /= np.linalg.norm(right)
    ET.SubElement(
        root.find("worldbody"),
        "camera",
        name="inspection",
        pos=_numbers(focus + 0.365 * back),
        fovy="28",
        xyaxes=_numbers(np.r_[right, np.cross(back, right)]),
    )
    return compile_scene(root), spec


def display_geometry(model, data):
    """Recover the actual loaded mesh, undoing MuJoCo mesh centering and rotation."""
    mesh = model.mesh("candidate_mesh")
    geom = data.geom("candidate_surface")
    body = data.body("candidate")
    i = mesh.vertadr[0]
    j = mesh.faceadr[0]
    xyz = model.mesh_vert[i : i + mesh.vertnum[0]]
    world = xyz @ geom.xmat.reshape(3, 3).T + geom.xpos
    points = (world - body.xpos) @ body.xmat.reshape(3, 3)
    return points * 1000, model.mesh_face[j : j + mesh.facenum[0]].copy()


def open_state(model):
    data = reset(model)
    for _ in range(1200):
        step(model, data, HOME, 0.0)
    mj.mj_forward(model, data)
    if data.warning.number.any() or data.ncon:
        raise ValueError("expected unloaded, contact-free arm")
    return data
