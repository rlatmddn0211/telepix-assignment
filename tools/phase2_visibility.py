"""Measure camera coverage of the five static CAD candidates using CP2 optics."""

import argparse
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from telepix.ik import _solve
from telepix.phase2.bench import (
    CASES,
    SOLAR,
    SOURCE,
    TOP,
    box,
    make_bench,
    mm,
    vec,
    visual,
)
from telepix.phase2.scene import PARTS, base_tree, compile_scene, open_state, part_spec
from telepix.phase2.views import GREEN, INK, MUTED, NAMES, PAPER, RED, text

CAMERAS = ("external", "wrist")
WIDTH, HEIGHT = 320, 240


def setup(part, template):
    root = base_tree()
    world = root.find("worldbody")
    # Recover local calibrations from the current CP2 bench; no duplicate constants.
    for key in CAMERAS:
        cam = template.cam(key)
        body = template.body(cam.bodyid[0])
        mount = world if body.id == 0 else world.find(f".//body[@name='{body.name}']")
        ET.SubElement(
            mount, "camera", name=key, pos=vec(cam.pos), quat=vec(cam.quat), fovy=vec(cam.fovy)
        )
    width, length, height = part_spec(part)["size_mm"]
    support = (80, 80) if part == "inhibit_pin" else (160, 172)
    box(world, "support", (*SOURCE, TOP / 2), (*support, TOP))
    item = ET.SubElement(world, "body", name="candidate", pos=mm((*SOURCE, TOP + height / 2)))
    visual(root, item, part, ".04 .54 .59 1" if part != "inhibit_pin" else ".96 .55 .17 1")
    # Box is a broad screening envelope only. Never integrate an intersecting pose.
    box(world, "envelope", (*SOURCE, TOP + height / 2), (width, length, height), "0 0 0 0", mass="0")
    model = compile_scene(root)
    for key in CAMERAS:
        for attr in ("pos", "quat", "fovy"):
            np.testing.assert_allclose(getattr(template.cam(key), attr), getattr(model.cam(key), attr))
    pickup_z = (
        CASES[part].pickup + CASES[part].tcp_above_center if part in CASES else TOP + height / 2 + 4.95
    )
    return model, pickup_z


def mask(renderer, model, data, camera, part, *, arm=True):
    robot = model.body_rootid[model.geom_bodyid] == model.body("base_link").id
    groups = model.geom_group[robot].copy()
    try:
        # Optical control only. No dynamics, collision mask or arm pose is altered.
        if not arm:
            model.geom_group[robot] = 5
        renderer.enable_segmentation_rendering()
        renderer.update_scene(data, camera=camera)
        ids, kinds = renderer.render().transpose(2, 0, 1)
        return (kinds == int(mj.mjtObj.mjOBJ_GEOM)) & (ids == model.geom("visual_" + part).id)
    finally:
        renderer.disable_segmentation_rendering()
        model.geom_group[robot] = groups


def observe(renderer, model, data, camera, part):
    renderer.update_scene(data, camera=camera)
    rgb = Image.fromarray(renderer.render())
    visible = mask(renderer, model, data, camera, part)
    unobstructed = mask(renderer, model, data, camera, part, arm=False)
    pixels, full = int(visible.sum()), int(unobstructed.sum())
    if np.any(visible & ~unobstructed):
        raise ValueError("arm occlusion control inconsistent")
    y, x = np.where(visible)
    bbox = [int(np.ptp(x) + 1), int(np.ptp(y) + 1)] if pixels else None
    return {
        "pixels": pixels,
        "bbox_wh_px": bbox,
        "without_arm_px": full,
        "arm_occlusion_pct": round(100 * (1 - pixels / full), 2) if full else None,
    }, rgb


def run_part(part, template, out):
    model, pickup_z = setup(part, template)
    data = open_state(model)
    record = {}
    views = {}
    with mj.Renderer(model, HEIGHT, WIDTH) as renderer:
        for stage, z in (("home", None), ("approach", pickup_z + 64), ("descend", pickup_z)):
            if z is not None:
                data.qpos[:6] = _solve(model, data, np.r_[SOURCE, z] / 1000, stage)
                mj.mj_forward(model, data)
            checks = {}
            for c in data.contact:
                a, b = (model.geom(i).name for i in c.geom)
                if "envelope" in (a, b):
                    key = b if a == "envelope" else a
                    checks[key] = min(float(c.dist * 1000), checks.get(key, 0))
            record[stage] = {
                "tcp_mm": (data.site("tcp").xpos * 1000).tolist(),
                "envelope_overlaps_mm": checks,
            }
            views[stage] = {}
            for cam in CAMERAS:
                info, frame = observe(renderer, model, data, cam, part)
                record[stage][cam] = info
                views[stage][cam] = frame
                frame.save(out / f"{part}_{stage}_{cam}.png")
    return record, views


def montage(rows, frames, dest):
    page = Image.new("RGB", (1880, 1268), PAPER)
    dr = ImageDraw.Draw(page)
    text(dr, 42, 48, "카메라에서 부품이 차지하는 면적", 36, INK, True)
    text(dr, 1838, 48, "320 × 240    /    부품이 보이는 픽셀 수", 24, MUTED, True, "rm")
    stages = (
        ("home", "external", "시작  ·  외부"),
        ("approach", "wrist", "접근  ·  손목"),
        ("descend", "external", "하강  ·  외부"),
        ("descend", "wrist", "하강  ·  손목"),
    )
    for i, part in enumerate(PARTS):
        x = 178 + i * 335
        text(dr, x, 112, NAMES[part][1], 21, INK, True)
        blocked = bool(rows[part]["descend"]["envelope_overlaps_mm"])
        if blocked:
            text(dr, x + 318, 112, "간섭", 20, RED, True, "rm")
        for j, (stage, cam, label) in enumerate(stages):
            y = 146 + j * 260
            if not i:
                text(dr, 30, y + 120, label, 19, MUTED, True)
            page.paste(frames[part][stage][cam], (x, y))
            color = RED if stage == "descend" and blocked else GREEN
            pixels = rows[part][stage][cam]["pixels"]
            dr.rectangle((x, y, x + 90, y + 34), fill=color)
            text(dr, x + 45, y + 17, f"{pixels:,}", 19, "white", True, "mm")
    text(
        dr,
        42,
        1221,
        "하강 시 주황색은 열린 패드가 부품 외곽과 겹치는 가상 자세다. 정지 영상의 픽셀 수만으로 인식률과 파지 성공률을 추정할 수 없다.",
        21,
        MUTED,
    )
    page.save(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/phase2/cp2/visibility"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows, frames = {}, {}
    template = make_bench(SOLAR, meshes=False)
    for part in PARTS:
        rows[part], frames[part] = run_part(part, template, args.out)
        print(part, rows[part]["descend"])
    montage(rows, frames, args.out / "comparison.png")
    payload = {
        "resolution_wh": [WIDTH, HEIGHT],
        "source_xy_mm": SOURCE.tolist(),
        "table_height_mm": TOP,
        "parts": rows,
    }
    (args.out / "visibility.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
