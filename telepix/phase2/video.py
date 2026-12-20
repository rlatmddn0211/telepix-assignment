"""Render saved CP2 states at 20 Hz. No controller, state interpolation or re-attempts."""

import argparse
import json
import os
from contextlib import ExitStack
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import av
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from .bench import Case, make_bench
from .views import text

LABELS = {
    "init": "시작",
    "settle": "초기 안정화",
    "approach": "부품 접근",
    "descend": "하강",
    "close": "그리퍼 닫기",
    "grasp": "파지 확인",
    "lift": "상승",
    "hold": "공중 유지",
    "transfer": "운반",
    "align": "장착면 접근",
    "seat": "정렬과 안착",
    "release": "그리퍼 열기",
    "retreat": "후퇴",
    "verify": "1초간 안착 확인",
}
REASONS = {
    "alignment": "정렬 오차 초과",
    "penetration": "관통 한계 초과",
    "collision": "예상 밖 접촉",
    "unstable_seat": "안착 조건 미달",
    "no_grasp": "파지 실패",
}
BG, GREY, WHITE, GREEN, ORANGE = "#11283a", "#b4c9d7", "#f6fafb", "#57e6c3", "#ffad78"
W, H = 1440, 810
FPS = 20


def camera(point, distance, azimuth, elevation):
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.lookat[:] = point
    cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
    return cam


def render(renderer, d, cam):
    renderer.update_scene(d, camera=cam)
    return Image.fromarray(renderer.render())


def board(model, d, large, small, case, record, k, report, final):
    d.qpos[:] = record["qpos"][k]
    d.qvel[:] = record["qvel"][k]
    d.time = record["time"][k]
    mj.mj_fwdPosition(model, d)
    p = record["xyz_mm"][k]
    view = camera(
        p / 1000 + [0.0, 0.0, 0.018 if case.solar else 0.004],
        0.244 if case.solar else 0.088,
        112 if case.solar else 92,
        -24 if case.solar else -14,
    )
    scene = Image.new("RGB", (W, H), BG)
    scene.paste(render(large, d, view), (0, 72))
    ext = camera([0.60, 0, 0.112], 0.478, 164, -30)
    scene.paste(render(small, d, ext), (960, 72))
    scene.paste(render(small, d, "wrist"), (960, 389))
    draw = ImageDraw.Draw(scene)

    def t(x, y, value, size=20, color=WHITE, heavy=True, anchor="lm"):
        text(draw, x, y, value, size, color, heavy, anchor)

    for x, y, name, extent in (
        (0, 72, "접촉부 추적", 150),
        (960, 72, "작업대", 104),
        (960, 389, "손목", 83),
    ):
        draw.rectangle((x, y, x + extent, y + 35), fill=BG)
        t(x + 16, y + 16, name, 16, GREY)
    t(26, 34, "PHASE 2   /   CP2", 19, GREEN)
    t(225, 34, "태양광 기판  ·  Y 프레임" if case.solar else "스위치 핀  ·  클램프", 25)
    trial = report["name"]
    test = (
        "개발 배치 " + trial[-2:]
        if trial.startswith("case_")
        else {
            "fine_y": "대조 시험  ·  Y +0.1 mm",
            "miss_x": "대조 시험  ·  X +1.5 mm",
            "higher_grip": "대조 시험  ·  파지 명령 증가",
        }.get(trial, trial)
    )
    t(636, 34, test, 20, GREY)
    status = LABELS[str(record["phase"][k])]
    color = GREEN
    if final:
        status = "통과" if report["success"] else REASONS.get(report["failure"], "실패")
        color = GREEN if report["success"] else ORANGE
    t(995, 34, status, 23, color)
    t(1410, 34, f"{d.time:05.2f} s", 23, WHITE, True, "rm")
    draw.rectangle((0, 704, W, 707), fill="#445e70")
    draw.rectangle((0, 704, round(W * d.time / report["duration_s"]), 707), fill=color)
    loads = record["loads_N"][k]
    err = record["error_mm"][k]
    items = [
        (26, "패드 내폭", f"{record['gap_mm'][k]:.2f} mm"),
        (258, "좌우 패드 접촉력", f"{loads[0]:.2f}  /  {loads[1]:.2f} N"),
        (572, "시작 높이 대비", f"{p[2] - case.pickup:+.2f} mm"),
        (844, "8개 구멍 최대 오차" if case.solar else "축 정렬 오차", f"{err:.3f} mm"),
        (1140, "정렬 기준", f"≤ {case.tolerance:g} mm"),
    ]
    for x, label, value in items:
        t(x, 734, label, 17, GREY, False)
        t(x, 772, value, 24)
    return scene


def record(src, dest, *, preview=False):
    report = json.loads(src.with_suffix(".json").read_text())
    case = Case(**report["parameters"])
    model = make_bench(case, report["offset_mm"], rail_height=report["rail_height_mm"])
    d = mj.MjData(model)
    dest.parent.mkdir(exist_ok=True, parents=True)
    with ExitStack() as stack:
        with np.load(src.with_suffix(".npz"), allow_pickle=False) as z:
            data = dict(z)
        n = len(data["time"])
        assert np.all(np.diff(data["time"]) > 0)
        large = stack.enter_context(mj.Renderer(model, 632, 956))
        small = stack.enter_context(mj.Renderer(model, 315, 480))
        if not preview:
            out = stack.enter_context(
                av.open(str(dest.with_suffix(".mp4")), "w", options={"movflags": "+faststart"})
            )
            stream = out.add_stream("libx264", rate=FPS)
            stream.width, stream.height, stream.pix_fmt = W, H, "yuv420p"
            stream.options = {"crf": "17", "preset": "fast"}
        chosen = {n - 1: "final"}
        for phase in ("grasp", "transfer", "seat", "retreat"):
            ix = np.flatnonzero(data["phase"] == phase)
            if len(ix):
                chosen.setdefault(int(ix[len(ix) // 2 if phase == "transfer" else -1]), phase)
        for k in sorted(chosen) if preview else range(n):
            final = k == n - 1
            frame = board(model, d, large, small, case, data, k, report, final)
            if k in chosen:
                frame.save(dest.with_name(dest.name + "_" + chosen[k] + ".png"))
            if not preview:
                for _ in range(FPS * 2 if final else 1):
                    out.mux(stream.encode(av.VideoFrame.from_image(frame)))
        if not preview:
            out.mux(stream.encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part")
    parser.add_argument("name")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--source", type=Path, default=Path("outputs/phase2/cp2"))
    parser.add_argument("--dest", type=Path, default=Path("results/phase2/cp2"))
    args = parser.parse_args()
    record(args.source / args.part / args.name, args.dest / args.part / args.name, preview=args.preview)
