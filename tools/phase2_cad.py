"""Prepare pinned OreSat comparison assets. Use requirements-cad.txt only for conversion."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "assets/vendor/oresat"
STUDY = ROOT / "outputs/oresat-study"
MANIFEST = ROOT / "assets/oresat/parts.json"
REVISION = "4c02299f908e8b60afd23ca562b4ec418d51ce56"
RAW = f"https://raw.githubusercontent.com/oresat/oresat-structure/{REVISION}/"

# Repository-relative path, local study alias, upstream Git blob SHA-1 and
# reference XYZ envelope in mm. 1.6 mm is a proxy thickness on card and cap.
PARTS = {
    "solar_pcb": (
        "Solar/build/SolarModulePCB.DXF",
        "Solar.dxf",
        "bd3e271124ff77f5e531dccdd494af22cd9f0138",
        (83, 100, 1.6),
    ),
    "inhibit_pin": (
        "BatteryCard/InhibitSwitch/build/OreSat_InhibitPin.STEP",
        "InhibitPin.step",
        "3c32792f20a3c3915b801254c67b8cca05595989",
        (5.4, 5.4, 20.6),
    ),
    "end_cap": (
        "Endcap/build/1U+ZEndCapPCB.DXF",
        "EndCap.dxf",
        "4eef9e25c8cea250fde5863b75f5e79ecf4fc3b4",
        (105.6, 105.6, 1.6),
    ),
    "card_wedge": (
        "Frames/build/CardWedge.STEP",
        "CardWedge.step",
        "906c9268840c9be33a25ae4bdeab1337c0f4a053",
        (72.8, 6.4, 2),
    ),
    "card": (
        "Cards/build/GenericCardPCBDefinition.DXF",
        "Card.dxf",
        "99b966a542f057bb16f985d7b5a465c7ed65a025",
        (99.8, 94.6, 1.6),
    ),
    "inhibit_clamp": (
        "BatteryCard/InhibitSwitch/build/OreSat_InhibitClampNormal.STEP",
        "InhibitClampNormal.step",
        "bccb586d220a3a9c40189b81a3fc6d2c7bfd9f22",
        (12.6, 10, 25),
    ),
    "frame_y": (
        "Frames/build/1U/1U_Y.STEP",
        "Frame_Y.step",
        "84b71a6eab7f79e1d1ee730fbcb82a46711fedf7",
        (83, 99.5, 11.5),
    ),
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source(part, offline):
    name, alias, git_blob, _ = PARTS[part]
    original = CACHE / "original" / name
    if original.exists():
        content = original.read_bytes()
    elif (STUDY / alias).exists():
        content = (STUDY / alias).read_bytes()
    elif offline:
        raise FileNotFoundError(f"Missing source for {part}: {original}")
    else:
        with urlopen(RAW + quote(name), timeout=60) as stream:
            content = stream.read()
    blob = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
    if blob != git_blob:
        raise ValueError(f"Source mismatch for {part}: expected {git_blob}, found {blob}")
    if not original.exists():
        original.parent.mkdir(parents=True, exist_ok=True)
        original.write_bytes(content)
    return original


def pcb_mesh(part, path):
    """Select closed DXF line/arc contours, ignoring dimensions, silk and construction lines."""
    import ezdxf
    import shapely as shp
    from shapely.ops import polygonize

    doc = ezdxf.readfile(path)
    if doc.units != 4:
        raise ValueError(f"{part}: expected DXF millimetres")
    edges, circles = [], []
    for entity in doc.modelspace():
        dxf = entity.dxf
        if entity.dxftype() == "LINE":
            points = [dxf.start, dxf.end]
        elif entity.dxftype() == "ARC":
            points = entity.flattening(0.003)
        elif entity.dxftype() == "CIRCLE":
            circles.append([round(x, 6) for x in (dxf.center.x, dxf.center.y, dxf.radius)])
            continue
        else:
            continue
        xy = np.asarray([tuple(vec)[:2] for vec in points]).round(5)
        edges.append(shp.LineString(xy))

    # The card contains a dimension line at y=-57.37, outside the physical board.
    profile = max(polygonize(edges), key=lambda p: shp.Polygon(p.exterior).area)
    if part != "end_cap":
        profile = shp.Polygon(profile.exterior)
    holes = []
    if part == "solar_pcb":
        # The two routed 10 x 16 mm openings, unlike cell placement outlines,
        # are retained. See the linked 1U PCB design for supporting geometry.
        cuts = [
            p
            for p in polygonize(edges)
            if np.allclose(np.subtract(p.bounds[2:], p.bounds[:2]), [10, 16])
        ]
        if len(cuts) != 2:
            raise ValueError("Solar PCB cutout mismatch")
        profile = profile.difference(shp.union_all(cuts))
    if part in ("solar_pcb", "end_cap"):
        holes = sorted([x, y] for x, y, r in circles if r == 1.05)
        if len(holes) != 8:
            raise ValueError(f"{part}: expected eight R1.05 circles")
        for hole in holes:
            point = shp.Point(hole)
            if not profile.contains(point):
                raise ValueError("Circle outside PCB")
            profile = profile.difference(point.buffer(1.05, quad_segs=16))
    if not profile.is_valid:
        raise ValueError(f"{part}: invalid DXF profile")

    height = PARTS[part][3][2]
    # CCW outer ring and CW inner rings for outward-facing side walls.
    profile = shp.orient_polygons(profile)
    points, faces = [], []
    for tri in shp.constrained_delaunay_triangles(profile).geoms:
        a, b, c = list(shp.orient_polygons(tri).exterior.coords)[:3]
        for z, coords in [(0, (a, c, b)), (height, (a, b, c))]:
            i = len(points)
            points.extend((x, y, z) for x, y in coords)
            faces.append((i, i + 1, i + 2))
    for ring in (profile.exterior, *profile.interiors):
        for a, b in zip(ring.coords[:-1], ring.coords[1:], strict=True):
            i = len(points)
            points += [(*a, 0), (*b, 0), (*b, height), (*a, height)]
            faces += [(i, i + 1, i + 2), (i, i + 2, i + 3)]
    p = np.array(points)
    ctr = (p.min(axis=0) + p.max(axis=0)) / 2
    centroid = np.array([profile.centroid.x, profile.centroid.y, height / 2])
    return (
        p - ctr,
        np.asarray(faces),
        {
            "source_kind": "DXF outline extruded for comparison",
            "source_center_mm": ctr.tolist(),
            "rotation": np.eye(3, dtype=int).tolist(),
            "volume_mm3": round(profile.area * height, 6),
            "uniform_centroid_mm": (centroid - ctr).round(6).tolist(),
            "visual_holes_xy_mm": holes,
            "visual_hole_diameter_mm": 2.1 if holes else None,
            "notes": {
                "solar_pcb": "Bare PCB only. R1.05 edge circles used. Components, cells and inner construction marks omitted.",
                "end_cap": "PCB with central and corner cutouts. Thickness assumed. Electronics omitted.",
                "card": "Closed router contour only. Thickness assumed. No populated components or connector.",
            }[part],
        },
    )


def step_mesh(part, path):
    from OCP.Bnd import Bnd_Box
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepGProp import BRepGProp
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.GeomAbs import GeomAbs_Cylinder
    from OCP.GProp import GProp_GProps
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    if "SI_UNIT ( .MILLI., .METRE. )" not in path.read_text(encoding="latin1"):
        raise ValueError(f"{part}: expected STEP mm unit")
    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone or not reader.TransferRoots():
        raise ValueError(f"{part}: STEP read failed")
    shape = reader.OneShape()
    bounds, props = Bnd_Box(), GProp_GProps()
    BRepBndLib.AddOptimal_s(shape, bounds, False, False)
    BRepGProp.VolumeProperties_s(shape, props)
    center = (np.asarray(bounds.CornerMin().Coord()) + bounds.CornerMax().Coord()) / 2
    # The clamp alone uses the mouth centre as a mating datum, not its AABB.
    if part == "inhibit_clamp":
        center = np.array([3.5, 4.9, 12.5])
    # Keep X for the pin and turn the head up. On the Y frame preserve the
    # direction of its pattern offset and turn the exterior towards +Z.
    rot = {
        "inhibit_pin": np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]]),
        "frame_y": np.diag([-1, 1, -1]),
    }.get(part, np.eye(3, dtype=int))
    mesher = BRepMesh_IncrementalMesh(shape, 0.005, False, 0.16, False)
    if not mesher.IsDone():
        raise ValueError(f"{part}: tessellation failed")
    ex = TopExp_Explorer(shape, TopAbs_FACE)
    points, faces, holes = [], [], set()
    while ex.More():
        face = TopoDS.Face(ex.Current())
        location = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, location)
        start = len(points) - 1
        points.extend(
            tri.Node(i).Transformed(location.Transformation()).Coord()
            for i in range(1, tri.NbNodes() + 1)
        )
        for i in range(1, tri.NbTriangles() + 1):
            a, b, c = tri.Triangle(i).Get()
            if face.Orientation() == TopAbs_REVERSED:
                b, c = c, b
            faces.append((a + start, b + start, c + start))
        surface = BRepAdaptor_Surface(face)
        if surface.GetType() == GeomAbs_Cylinder:
            cyl = surface.Cylinder()
            axis = rot @ np.array(cyl.Axis().Direction().Coord())
            if np.isclose(cyl.Radius(), 0.8) and abs(axis[2]) > 0.999:
                pt = rot @ (np.asarray(cyl.Location().Coord()) - center)
                holes.add(tuple(pt[:2].round(5)))
        ex.Next()
    inertia = props.MatrixOfInertia()
    tensor = np.array([[inertia.Value(a, b) for b in (1, 2, 3)] for a in (1, 2, 3)])
    return (
        (np.asarray(points) - center) @ rot.T,
        np.asarray(faces),
        {
            "source_kind": "STEP solid",
            "source_center_mm": center.round(6).tolist(),
            "rotation": rot.tolist(),
            "volume_mm3": round(props.Mass(), 6),
            "uniform_centroid_mm": (rot @ (np.asarray(props.CentreOfMass().Coord()) - center))
            .round(6)
            .tolist(),
            "axial_r08_xy_mm": sorted(holes),
            "uniform_inertia_over_mass_mm2": (rot @ tensor @ rot.T / props.Mass()).round(9).tolist(),
        },
    )


def check_mesh(part, vertices_mm, expected):
    if not np.isfinite(vertices_mm).all():
        raise ValueError(f"{part}: nonfinite coordinates")
    if not np.allclose(np.ptp(vertices_mm, axis=0), expected, rtol=0, atol=0.01):
        raise ValueError(f"{part}: dimensions or axes mismatch")
    expected_center = [-3.5, 0.1, -12.5] if part == "inhibit_clamp" else [0, 0, 0]
    if not np.allclose((vertices_mm.max(0) + vertices_mm.min(0)) / 2, expected_center, atol=0.01):
        raise ValueError(f"{part}: off-center mesh")


def prepare(part, offline):
    name, _, git_blob, dims = PARTS[part]
    original = source(part, offline)
    converter = pcb_mesh if name.endswith("DXF") else step_mesh
    raw, triangles, info = converter(part, original)
    vertices, index = np.unique(raw.round(7), axis=0, return_inverse=True)
    faces = index[triangles]
    check_mesh(part, vertices, dims)
    a, b, c = vertices[faces].transpose(1, 0, 2)
    volume = np.einsum("ij,ij->", a, np.cross(b, c)) / 6
    if not np.isclose(volume, info["volume_mm3"], rtol=0.005):
        raise ValueError(f"{part}: inconsistent winding or volume")
    obj = CACHE / (part + ".obj")
    with obj.open("w", encoding="ascii") as stream:
        print(f"# oresat/oresat-structure {REVISION}/{name} (metres)", file=stream)
        np.savetxt(stream, vertices * 0.001, fmt="v %.10g %.10g %.10g")
        np.savetxt(stream, faces + 1, fmt="f %d %d %d")
    return {
        "url": RAW + quote(name),
        "source": original.relative_to(ROOT).as_posix(),
        "sha256": sha256(original),
        "git_blob": git_blob,
        "size_mm": list(dims),
        "mesh_size_mm": np.ptp(vertices, axis=0).round(6).tolist(),
        "obj": obj.relative_to(ROOT).as_posix(),
        "obj_sha256": sha256(obj),
        "obj_unit": "m",
        "faces": len(faces),
        **info,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="require cached original files")
    args = parser.parse_args()
    parts = {}
    for key in PARTS:
        parts[key] = prepare(key, args.offline)
        print(key, parts[key]["mesh_size_mm"], parts[key]["faces"])
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    clamp = parts.pop("inhibit_clamp")
    MANIFEST.with_name("inhibit_clamp.json").write_text(
        json.dumps(clamp, indent=2, allow_nan=False) + "\n"
    )
    MANIFEST.write_text(json.dumps(parts, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
