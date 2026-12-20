#!/usr/bin/env python3
"""Fetch pinned A0912 and 2F-85 sources, then convert A0912 meshes for MuJoCo."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
import xml.etree.ElementTree as ET

import numpy as np

VENDOR = Path(__file__).resolve().parents[1] / "assets" / "vendor"
ARM = VENDOR / "a0912"
HAND = VENDOR / "robotiq_2f85"
DOOSAN = "8a17c43590f30ed21b229fa9beb0047e66def641"
MENAGERIE = "c78175e250ba36b0c131b8886bdce64eb77bb22a"
RAW = "https://raw.githubusercontent.com"
ARM_URL = f"{RAW}/DoosanRobotics/doosan-robot2/{DOOSAN}"
HAND_URL = f"{RAW}/google-deepmind/mujoco_menagerie/{MENAGERIE}/robotiq_2f85"


def fetch(url, path, *, refresh=False):
    if refresh or not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(url, timeout=60) as response:
            data = response.read()
        if not data or data.startswith(b"version https://git-lfs"):
            raise ValueError(f"Missing asset at {url}")
        tmp = path.with_suffix(path.suffix + ".part")
        tmp.write_bytes(data)
        tmp.replace(path)
    return path


def source_arrays(path, scale):
    """Read this model's Blender-exported Z-up COLLADA triangles and normals."""
    scene = ET.parse(path)
    for tag in scene.iter():
        tag.tag = tag.tag.split("}")[-1]
    if scene.findtext("asset/up_axis") != "Z_UP":
        raise ValueError(f"Unexpected up axis in {path}")
    scale = scale * float(scene.find("asset/unit").attrib["meter"])
    meshes = {"#" + g.attrib["id"]: g.find("mesh") for g in scene.findall(".//geometry")}
    # Include all scene instances. A0912_2_1 has a second, transformed mesh.
    for node in scene.findall(".//visual_scene/node[instance_geometry]"):
        mesh = meshes[node.find("instance_geometry").attrib["url"]]
        transform = np.fromstring(node.findtext("matrix"), sep=" ").reshape(4, 4)
        linear = scale[:, None] * transform[:3, :3]
        translation = scale * transform[:3, 3]
        sources = {
            "#" + s.attrib["id"]: np.fromstring(s.findtext("float_array"), sep=" ").reshape(-1, 3)
            for s in mesh.findall("source")
        }
        triangles = mesh.find("triangles")
        inputs = triangles.findall("input")
        if [(i.get("semantic"), i.get("offset")) for i in inputs] != [("VERTEX", "0"), ("NORMAL", "1")]:
            raise ValueError(f"Unexpected triangle inputs in {path}")
        verts = sources[mesh.find("vertices/input").attrib["source"]] @ linear.T + translation
        normals = sources[inputs[1].attrib["source"]] @ np.linalg.inv(linear)
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        indices = np.fromstring(triangles.findtext("p"), dtype=int, sep=" ")
        yield verts, normals, indices.reshape(int(triangles.attrib["count"]), 3, 2)


def convert(path, dest, scale):
    dest.parent.mkdir(parents=True, exist_ok=True)
    offset = np.array([1, 1])  # OBJ uses independent, one-based vertex and normal indices.
    with dest.open("w", encoding="ascii") as obj:
        print("# Doosan Robotics Inc. A0912, converted from COLLADA to OBJ in metres", file=obj)
        for verts, normals, indices in source_arrays(path, scale):
            np.savetxt(obj, verts, fmt="v %.9g %.9g %.9g")
            np.savetxt(obj, normals, fmt="vn %.9g %.9g %.9g")
            np.savetxt(obj, (indices + offset).reshape(-1, 6), fmt="f %d//%d %d//%d %d//%d")
            offset += [len(verts), len(normals)]
        if offset[0] == 1:
            raise ValueError(f"No geometry in {path}")


def main():
    stamp = VENDOR / "revisions.txt"
    revisions = f"DoosanRobotics/doosan-robot2 {DOOSAN}\ngoogle-deepmind/mujoco_menagerie {MENAGERIE}\n"
    refresh = not stamp.is_file() or stamp.read_text() != revisions
    desc = ARM_URL + "/dsr_description2"
    arm = ET.parse(fetch(desc + "/urdf/a0912.urdf", ARM / "a0912.urdf", refresh=refresh))
    hand = ET.parse(fetch(HAND_URL + "/2f85.xml", HAND / "2f85.xml", refresh=refresh))
    files = [(ARM_URL + "/LICENSE", ARM / "LICENSE"), (HAND_URL + "/LICENSE", HAND / "LICENSE")]
    for mesh in hand.findall("asset/mesh"):
        name = "assets/" + mesh.attrib["file"]
        files.append((HAND_URL + "/" + name, HAND / name))
    jobs = []
    for role in ("visual", "collision"):
        for mesh in arm.findall(f"link/{role}/geometry/mesh"):
            name = mesh.attrib["filename"].removeprefix("package://dsr_description2/")
            files.append((desc + "/" + name, ARM / name))
            dest = ARM / role / (Path(name).stem + ".obj")
            jobs.append((ARM / name, dest, np.fromstring(mesh.attrib["scale"], sep=" ")))
    with ThreadPoolExecutor(max_workers=6) as pool:
        for job in [pool.submit(fetch, url, path, refresh=refresh) for url, path in files]:
            job.result()
    stamp.write_text(revisions)
    for job in jobs:
        convert(*job)
    print(f"Prepared {len(jobs)} A0912 meshes and Robotiq 2F-85 in {VENDOR}")


if __name__ == "__main__":
    main()
