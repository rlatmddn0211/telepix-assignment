"""CP2 scene with a free stepped peg and a chamfered, hollow socket."""

from math import pi, tan
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from .build import MODEL
from .robot import reset

SOCKET = (0.60, 0.14, 0.028)  # Mouth centre in base_link, metres.
CENTER = (0.60, -0.14)
PLACEMENTS = (
    CENTER,
    *((x, y) for x in (0.54, 0.60, 0.66) for y in (-0.19, -0.14, -0.09) if (x, y) != CENTER),
    (0.57, -0.115),
)
INITIAL_Z = 0.0001
WALL_COUNT = 24


def _numbers(values):
    return " ".join(f"{v:.12g}" for v in values)


def _add_socket(world, assets):
    # Adjacent convex wedges meet at their side faces. One mesh of the
    # complete ring would have a solid convex hull blocking the opening.
    section = ((.017, 0), (.045, 0), (.045, .028), (.020, .028), (.017, .025))
    vertices = [(r, side * r * tan(pi / WALL_COUNT), z - SOCKET[2])
                for r, z in section for side in (-1, 1)]
    ET.SubElement(assets, "mesh", name="socket_wall", vertex=_numbers(np.ravel(vertices)))
    socket = ET.SubElement(world, "body", name="socket", pos=_numbers(SOCKET))
    for i in range(WALL_COUNT):
        ET.SubElement(socket, "geom", name=f"socket_{i:02d}", type="mesh",
                      mesh="socket_wall", material="teal", priority="1",
                      solref=".004 1", solimp=".95 .99 .001",
                      euler=_numbers((0, 0, 2 * pi * i / WALL_COUNT)))


def _add_peg(world):
    peg = ET.SubElement(world, "body", name="peg", pos=_numbers((*CENTER, INITIAL_Z)))
    ET.SubElement(peg, "freejoint", name="peg_free")
    ET.SubElement(peg, "geom", name="stem", type="cylinder", size=".014 .012",
                  pos="0 0 .012", mass=".02", priority="1", solref=".004 1",
                  solimp=".95 .99 .001", friction=".7 .005 .0001", material="stem_metal")
    ET.SubElement(peg, "geom", name="handle", type="cylinder", size=".023 .022",
                  pos="0 0 .046", mass=".08", friction=".7 .005 .0001", material="coral")
    # Painted cap has no mass or collision surface.
    ET.SubElement(peg, "geom", name="paint", type="cylinder", size=".0228 .0001",
                  pos="0 0 .068", mass="0", contype="0", conaffinity="0",
                  group="2", rgba="1 .49 .19 1")


def _scene():
    if not MODEL.is_file():
        raise FileNotFoundError("Build the CP1 model first with python -m telepix.build")
    root = ET.parse(MODEL).getroot()
    assets = root.find("asset")
    world = root.find("worldbody")
    ET.SubElement(assets, "material", name="coral", rgba=".98 .235 .066 1", specular=".22")
    ET.SubElement(assets, "material", name="stem_metal", rgba=".76 .46 .23 1", specular=".35")
    ET.SubElement(assets, "material", name="teal", rgba=".035 .515 .485 1", specular=".3")
    _add_socket(world, assets)
    _add_peg(world)
    # The peg was appended after all the moving links of the original arm.
    home = root.find("keyframe/key[@name='home']")
    home.set("qpos", home.get("qpos") + " " + _numbers((*CENTER, INITIAL_Z, 1, 0, 0, 0)))
    ET.SubElement(world, "camera", name="external", pos="1.14 -.374 .41",
                  xyaxes=".553 .833 0 -.37 .245 .896", fovy="30.5")
    flange = world.find(".//body[@name='link_6']")
    ET.SubElement(flange, "camera", name="wrist", pos="0 -.132 .046",
                  xyaxes="-1 0 0 0 .84 -.542", fovy="68")
    return root


def make_model() -> mj.MjModel:
    """Compile directly from CP1 and resolve mesh paths independently of cwd."""
    scene = _scene()
    scene.find("compiler").set("meshdir", str(MODEL.parent))
    return mj.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"))


def reset_task(model, xy=CENTER) -> mj.MjData:
    """Return the home state before gravity settling, at simulation time zero."""
    xy = np.asarray(xy, dtype=float)
    if xy.shape != (2,) or not np.isfinite(xy).all():
        raise ValueError("Expected a finite (x, y) pair in metres")
    data = reset(model)
    data.joint("peg_free").qpos[:] = (*xy, INITIAL_Z, 1, 0, 0, 0)
    mj.mj_forward(model, data)
    return data


if __name__ == "__main__":
    tree = ET.ElementTree(_scene())
    ET.indent(tree)
    path = MODEL.with_name("cp2.xml")
    tree.write(path, encoding="utf-8")
    print(path)
