"""Build an inspectable MuJoCo scene from the pinned Doosan URDF and Menagerie MJCF."""

from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

ASSETS = Path(__file__).resolve().parents[1] / "assets"
URDF = ASSETS / "vendor/a0912/a0912.urdf"
MODEL = ASSETS / "a0912_2f85.xml"
HOME = np.deg2rad([0, 15, 95, 180, -70, 0])
# Simulated position servos. Limits come from the URDF, gains are simulation choices.
KP = (5000, 6500, 4200, 750, 750, 250)
KV = (310, 420, 200, 21, 28, 6)


def _arm_link(body, link, assets):
    inertial = link.find("inertial")
    tensor = inertial.find("inertia")
    full = " ".join(tensor.attrib[k] for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz"))
    ET.SubElement(body, "inertial", pos=inertial.find("origin").get("xyz"),
                  mass=inertial.find("mass").get("value"), fullinertia=full)
    for kind in ("visual", "collision"):
        for element in link.findall(kind):
            part = Path(element.find("geometry/mesh").get("filename")).stem
            name = f"{kind}_{part}"
            ET.SubElement(assets, "mesh", name=name, file=f"vendor/a0912/{kind}/{part}.obj")
            origin = element.find("origin")
            geom = ET.SubElement(body, "geom", type="mesh", mesh=name, name=name,
                                 pos=origin.get("xyz"), euler=origin.get("rpy"))
            if kind == "visual":
                material = "ceramic"
                if part == "A0912_0_0":
                    material = "graphite"
                elif part in {"A0912_1_0", "A0912_1_2", "A0912_3_0", "A0912_5_0", "A0912_6_0"}:
                    material = "alloy"
                geom.attrib.update(group="2", contype="0", conaffinity="0", material=material)
            else:
                geom.attrib.update(group="3", rgba=".25 .74 .86 .35")


def _attach_gripper(scene, flange, actuators):
    folder = Path("vendor/robotiq_2f85")
    hand = ET.parse(ASSETS / folder / "2f85.xml")
    scene.append(hand.find("default"))
    # Slightly lighter metal for readability against the worktop.
    hand.find("asset/material[@name='black']").set("rgba", ".225 .255 .30 1")
    for mesh in hand.findall("asset/mesh"):
        mesh.set("file", (folder / "assets" / mesh.get("file")).as_posix())
    scene.find("asset").extend(hand.find("asset"))
    # Menagerie already places base_mount 7 mm above the attachment plane.
    flange.append(hand.find("worldbody/body"))
    ET.SubElement(flange, "site", name="tcp", pos="0 0 .1558", size=".003", group="5")
    ET.SubElement(flange, "camera", name="detail", pos=".14 .43 .065",
                  xyaxes=".95 -.31 0 -.017 -.053 -.998", fovy="28")
    for tag in ("contact", "tendon", "equality"):
        scene.append(hand.find(tag))
    actuators.extend(hand.find("actuator"))


def build():
    if not URDF.is_file():
        raise FileNotFoundError("Run python tools/fetch_assets.py before building.")
    source = ET.parse(URDF)
    links = {link.get("name"): link for link in source.findall("link")}
    scene = ET.parse(ASSETS / "studio.xml").getroot()
    assets, world = scene.find("asset"), scene.find("worldbody")
    actuators = ET.SubElement(scene, "actuator")
    body = ET.SubElement(world, "body", name="base_link")
    _arm_link(body, links["base_link"], assets)
    # Only the moving chain is used. The auxiliary fixed frame "base" is
    # not an arm joint and Menagerie uses that name for the gripper housing.
    joints = source.findall("joint[@type='revolute']")
    for joint, kp, kv in zip(joints, KP, KV, strict=True):
        if body.get("name") != joint.find("parent").get("link"):
            raise ValueError("Expected serial A0912 chain")
        name = joint.get("name")
        child = joint.find("child").get("link")
        origin = joint.find("origin")
        body = ET.SubElement(body, "body", name=child, pos=origin.get("xyz"), euler=origin.get("rpy"))
        _arm_link(body, links[child], assets)
        limit = joint.find("limit")
        bounds = f"{limit.get('lower')} {limit.get('upper')}"
        effort = limit.get("effort")
        ET.SubElement(body, "joint", name=name, type="hinge", axis=joint.find("axis").get("xyz"),
                      range=bounds, armature=".015")
        ET.SubElement(actuators, "position", name=name, joint=name, kp=str(kp), kv=str(kv),
                      ctrlrange=bounds, forcerange=f"-{effort} {effort}")
    _attach_gripper(scene, body, actuators)
    q = " ".join(str(float(x)) for x in HOME)
    ET.SubElement(ET.SubElement(scene, "keyframe"), "key", name="home",
                  qpos=q + " 0" * 8, ctrl=q + " 0")
    ET.indent(scene)
    scene_path = MODEL.with_suffix(".tmp.xml")
    try:
        ET.ElementTree(scene).write(scene_path, encoding="utf-8")
        model = mj.MjModel.from_xml_path(str(scene_path))
        scene_path.replace(MODEL)
    finally:
        scene_path.unlink(missing_ok=True)
    print(f"{MODEL.name}: {model.njnt} joints, {model.nu} actuators, {model.nmesh} meshes")


if __name__ == "__main__":
    build()
