"""Small subassembly fixtures for Phase 2 CP2. Dimensional inputs are mm."""

import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np

from .scene import MESHES, base_tree, compile_scene, part_spec

SOURCE = np.array([600.0, -120.0])
TARGET = np.array([600.0, 120.0])  # mounting pattern center, not the frame center
TOP = 46.0
HOLES = np.array([(x, y, 0.0) for x in (-39.5, 39.5) for y in (-45.0, -15.0, 15.0, 45.0)])
# Exact nominal center alignment, not an estimate of part manufacturing tolerances.
OFFSETS = [
    (0, 0),
    (-10, -10),
    (10, -10),
    (-10, 10),
    (10, 10),
    (-10, 0),
    (10, 0),
    (0, -10),
    (0, 10),
    (5, -5),
]


@dataclass(frozen=True)
class Case:
    part: str
    grip: float
    tcp_above_center: float
    mass_g: float
    half_height: float
    drop: float
    release_above: float
    tolerance: float
    friction: float = 0.60

    @property
    def solar(self):
        return self.part == "solar_pcb"

    @property
    def pickup(self):
        return TOP + self.half_height

    @property
    def goal(self):
        return self.pickup - self.drop


# Bare PCB with the lateral rails represented by their envelopes.
# The pin's mass is estimated from its STEP volume and 2.70 g/cm³.
SOLAR = Case("solar_pcb", 0.032, 4.95, 25.0, 0.80, 0.0, 0.10, 0.05)
PIN = Case("inhibit_pin", 0.911, 26.45, 0.8273, 10.3, 18.6, 0.12, 0.125)
CASES = {case.part: case for case in (SOLAR, PIN)}


def vec(values):
    return " ".join(f"{x:.12g}" for x in values)


def mm(values):
    return vec(np.asarray(values) * 0.001)


def box(body, name, center, span, color=".22 .36 .46 1", **opts):
    return ET.SubElement(
        body,
        "geom",
        name=name,
        type="box",
        pos=mm(center),
        size=mm(np.asarray(span) / 2),
        rgba=color,
        **opts,
    )


def visual(root, body, name, color, pos=(0, 0, 0)):
    part_spec(name)
    ET.SubElement(
        root.find("asset"),
        "mesh",
        name=name,
        file=str(MESHES / (name + ".obj")),
        scale="1 1 1",
        inertia="convex",
    )
    ET.SubElement(
        body,
        "geom",
        type="mesh",
        mesh=name,
        name="visual_" + name,
        pos=mm(pos),
        contype="0",
        conaffinity="0",
        mass="0",
        rgba=color,
        group="2",
    )


def pin_guide(root, base, contact, meshes):
    color = "0 0 0 0" if meshes else ".88 .65 .31 1"
    if meshes:
        visual(root, base, "inhibit_clamp", ".21 .64 .66 1")
    # Local bore interface at the solid 4.8 mm end of the clamp, open space below.
    # Each sector has a flat inner face tangent to the nominal 2.375 mm radius (STEP).
    n = 32
    vertices = [
        (r, s * r * np.tan(np.pi / n), z) for r in (2.375, 2.8) for s in (-1, 1) for z in (-4.8, 0)
    ]
    ET.SubElement(root.find("asset"), "mesh", name="sector", vertex=mm(np.ravel(vertices)))
    for i in range(n):
        ET.SubElement(
            base,
            "geom",
            type="mesh",
            mesh="sector",
            name=f"rim_{i}",
            euler=vec((0, 0, 2 * i * np.pi / n)),
            rgba=color,
            **contact,
        )
    box(base, "bracket", (-6.3, 0.1, -2.4), (7, 10, 4.8), color, **contact)
    # Rectangular boundaries of the slotted clamp, outside the bore and under its lip.
    for side in (-1, 1):
        y = 5.1 if side == 1 else 4.9
        box(base, f"wing_{side}", (0, side * (2.8 + y) / 2, -2.4), (5.6, y - 2.8, 4.8), color, **contact)
        box(
            base,
            f"cheek_{side}",
            (-3.5, side * (2.9 + y) / 2, -14.9),
            (12.6, y - 2.9, 20.2),
            color,
            **contact,
        )
    box(base, "post", (-3.5, 0.1, -TOP / 2 - 12.5), (13, 10, TOP - 25))
    box(base, "foot", (0, 0, 2 - TOP), (40, 40, 4))


def make_bench(case, offset=(0, 0), *, meshes=True, rail_height=None):
    root = base_tree()
    world = root.find("worldbody")
    start = SOURCE + np.asarray(offset, dtype=float)
    if start.shape != (2,) or not np.isfinite(start).all() or case.mass_g <= 0:
        raise ValueError("invalid initial state")
    src = ET.SubElement(world, "body", name="stand", pos=mm((*SOURCE, TOP)))
    dst = ET.SubElement(world, "body", name="fixture", pos=mm((*TARGET, TOP)))
    init = np.r_[start, case.pickup + 0.05] / 1000
    part = ET.SubElement(world, "body", name="part", pos=vec(init))
    ET.SubElement(part, "freejoint", name="part_free")
    home = root.find("keyframe/key[@name='home']")
    home.set("qpos", home.get("qpos") + " " + vec(init) + " 1 0 0 0")
    contact = {
        "priority": "1",
        "solref": ".004 1",
        "solimp": ".95 .99 .001",
        "friction": vec((case.friction, 0.0001, 0.00001)),
    }
    shade = "0 0 0 0" if meshes else ".1 .66 .72 1"
    if case.solar:
        box(src, "support", (0, 0, -TOP / 2), (160, 172, TOP), ".26 .40 .52 1", **contact)
        box(dst, "stand_y", (0, 0.25, -TOP / 2 - 5.75), (64, 80, TOP - 11.5))
        # Outer bearing strips. Recesses are left open. No screw/pin insertion.
        for i, x in enumerate((-39.25, 39.25)):
            box(dst, f"land_{i}", (x, 0.25, -3), (4.5, 99.5, 6), shade, **contact)
        if rail_height is not None:
            for side in (-1, 1):
                box(
                    dst,
                    f"rail_{side}",
                    (side * 45.75, 0.25, rail_height - 4.25),
                    (8.5, 113.5, 8.5),
                    ".33 .39 .45 1",
                    **contact,
                )
        # Outer edge contact only. Rounded corners and holes are visual.
        box(
            part,
            "pcb",
            (0, 0, 0),
            (83, 100, 2 * case.half_height),
            shade,
            mass=vec([case.mass_g * 0.001]),
            **contact,
        )
        if meshes:
            holes = np.array(part_spec("solar_pcb")["visual_holes_xy_mm"])
            frame = np.array(part_spec("frame_y")["axial_r08_xy_mm"])
            np.testing.assert_allclose(holes, HOLES[:, :2], atol=1e-6)
            np.testing.assert_allclose(holes, frame + [0, 0.25], atol=1e-6)
            visual(root, dst, "frame_y", ".38 .47 .54 1", (0, 0.25, -5.75))
            visual(root, part, case.part, ".04 .54 .59 1")
    else:
        box(src, "support", (0, 0, -TOP / 2), (80, 80, TOP), ".26 .40 .52 1", **contact)
        pin_guide(root, dst, contact, meshes)
        # Hollow center and tip fillet omitted from collision. Use the STEP mass properties.
        ET.SubElement(
            part,
            "inertial",
            pos=mm([0, 0, -0.179234]),
            mass=vec([case.mass_g * 0.001]),
            diaginertia=vec(np.array([38.3575904, 38.3575904, 2.91596129]) * case.mass_g * 1e-9),
        )
        for name, z, r, h in [("cap", 9.3, 2.7, 2), ("shaft", -1, 2.25, 18.6)]:
            ET.SubElement(
                part,
                "geom",
                name=name,
                type="cylinder",
                size=mm((r, h / 2)),
                pos=mm((0, 0, z)),
                rgba=shade,
                **contact,
            )
        if meshes:
            visual(root, part, case.part, ".96 .55 .17 1")
    ET.SubElement(
        world,
        "camera",
        name="external",
        pos="1.14 -.374 .41",
        xyaxes=".553 .833 0 -.37 .245 .896",
        fovy="30.5",
    )
    ET.SubElement(
        world.find(".//body[@name='link_6']"),
        "camera",
        name="wrist",
        pos="0 -.132 .046",
        xyaxes="-1 0 0 0 .84 -.542",
        fovy="68",
    )
    return compile_scene(root)
