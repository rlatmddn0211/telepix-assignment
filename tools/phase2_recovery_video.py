"""Render audited CP3 states. Run with .venv/bin/python -m tools.phase2_recovery_video."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import av
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from telepix.phase2.bench import Case, make_bench
from telepix.phase2.video import LABELS, camera, render
from telepix.phase2.views import text

W, H, FPS = 1600, 900, 20
MARGIN, PW, PH = 40, 744, 412
PAPER, INK, SUB, LINE = "#f4f7f8", "#0d2b3d", "#446278", "#cddae1"
RED, GREEN = "#ad4424", "#00705f"
HERE = Path(__file__).resolve().parents[1]


class Recording:
    """One immutable simulator trajectory, on the original common clock."""

    def __init__(self, directory):
        files = json.loads((directory / "audit.json").read_text())["files"]
        for name in ("trial.json", "trace.npz"):
            if hashlib.sha256((directory / name).read_bytes()).hexdigest() != files[name]:
                raise ValueError(f"Hash mismatch in {directory}/{name}")
        r = self.report = json.loads((directory / "trial.json").read_text())
        with np.load(directory / "trace.npz", allow_pickle=False) as z:
            self.z = z = dict(z)
        self.start = int(z["ms"][0])
        self.end = int(z["ms"][-1])
        self.cols = {str(name): i for i, name in enumerate(z["telemetry_columns"])}
        self.peak = float(r["max_verify_error_mm"])
        self.tol = float(r["case"]["tolerance"])
        if (r["split"] != "dev" or r["fps"] != FPS or self.end != r["elapsed_ms"]
                or r["physics_hz"] != 1000 or np.any(np.diff(z["ms"]) != 1000 // FPS)):
            raise ValueError("Expected complete CP3 development recordings")
        trace = z["telemetry"]
        np.testing.assert_array_equal(trace[:, self.cols["ms"]], np.arange(self.start+1, self.end+1))
        start = r["events_ms"]["retreat"] - self.start - 1
        errors = trace[start:, self.cols["error_mm"]]
        if len(errors) < 1000 or abs(errors.max() - self.peak) > 1e-9:
            raise ValueError("Verification peak is inconsistent with the trace")
        self.case = Case(**r["case"])
        self.peak_ms = self.start + start + 1 + int(np.argmax(errors))

    def worst(self, ms):
        coords = [self.cols[f"hole_{i}_{a}_mm"] for i in range(8) for a in "xy"]
        idx = min(self.end, ms) - self.start - 1
        xy = self.z["telemetry"][idx, coords].reshape(8, 2)
        return xy[np.linalg.norm(xy, axis=1).argmax()]

    def pose(self, ms):
        k = min(ms, self.end)
        i = (k - self.start) // 50
        if k < self.start or k != self.z["ms"][i]:
            raise ValueError("Frame is not on a saved control boundary")
        return i, k

    def value(self, ms, name):
        _, t = self.pose(ms)
        return float(self.z["telemetry"][t - self.start - 1, self.cols[name]])

    def label(self, ms):
        i, _ = self.pose(ms)
        key = str(self.z["phase"][min(i, len(self.z["phase"]) - 1)])
        return LABELS[key]


def offset_map(canvas, right, xy, tolerance, side):
    """Measure the worst hole against its own frame axis, same scale on both sides."""
    scale = 3
    card = Image.new("RGB", (scale * 198, scale * 258), INK)
    draw = ImageDraw.Draw(card)
    color = ("#ffa578", "#45edc4")[side]

    def label(x, y, value, fill=PAPER):
        text(draw, x*scale, y*scale, value, 16*scale, fill, True, "mm")

    def line(x0, y0, x1, y1, width, tint):
        draw.line((x0*scale, y0*scale, x1*scale, y1*scale),
                  width=width*scale, fill=tint)

    def point(x, y, radius, tint, filled=False):
        draw.ellipse(tuple(scale * v for v in (x-radius, y-radius, x+radius, y+radius)),
                     outline=tint, width=scale*2, fill=tint if filled else None)

    label(99, 20, "최대 오차 지점  ·  XY")
    x, y = 98, 121
    line(x-73, y, x+72, y, 1, SUB)
    line(x, y-71, x, y+75, 1, SUB)
    label(114, y-70, "Y", LINE)
    label(x+81, y, "X", LINE)
    pixels = 130
    dx, dy = xy * pixels
    line(x, y, x+dx, y-dy, 1, color)
    point(x, y, tolerance * pixels, PAPER)
    point(x+dx, y-dy, 3.5, color, True)
    point(30, 216, 5, PAPER)
    label(108, 216, "허용 반경 0.05 mm")
    point(30, 241, 4, color, True)
    label(93, 241, "구멍 중심", color)
    canvas.paste(card.resize((198, 258), Image.Resampling.LANCZOS), (right-211, 373))


class Comparison:
    def __init__(self, root):
        a, b = self.pair = tuple(Recording(root / "raw" / n)
                                 for n in ("bias_y", "bias_y_pregrasp"))
        ra, rb = a.report, b.report
        self.fork = rb["branch_ms"]
        self.corrected = self.fork + 50 * rb["correction_steps"]
        if (ra["success"] or not rb["success"] or rb["parent_id"] != ra["id"]
                or self.fork != b.start or self.fork != 2300 or self.corrected != 2700
                or ra["error_mm"] != [0, .5] or not b.peak <= a.tol < a.peak
                or any(ra[k] != rb[k] for k in ("case", "rail_mm", "xy_um", "files_version"))):
            raise ValueError("Expected the +0.5 mm pregrasp correction pair")
        idx, _ = a.pose(self.fork)
        for field in ("qpos", "qvel", "signature", "prev_target", "velocity"):
            np.testing.assert_array_equal(a.z[field][idx], b.z[field][0])
        self.end = max(a.end, b.end)
        self.model = make_bench(a.case, np.asarray(ra["xy_um"]) / 1000,
                                rail_height=ra["rail_mm"])
        self.d = mj.MjData(self.model)

    def view(self, renderer, rec, ms):
        i, t = rec.pose(ms)
        d = self.d
        d.qpos[:] = rec.z["qpos"][i]
        d.qvel[:] = rec.z["qvel"][i]
        d.time = t / 1000
        mj.mj_fwdPosition(self.model, d)
        # Wider shared view while approaching. Only the display camera moves.
        pcb = d.body("part").xpos
        u = float(np.clip((ms - 800) / 2300, 0, 1))
        u = u * u * (3 - 2 * u)
        focus = pcb + [0., .073 * (1-u), .022 + .055 * (1-u)]
        cam = camera(focus, .248 + .23 * (1-u), 117 + 38 * (1-u), -28 - 6 * (1-u))
        return render(renderer, d, cam)

    def annotation(self, ms, final):
        if final:
            return "손을 뗀 뒤 그리퍼가 30 mm 후퇴한 시점부터 1초 이상, 체결 구멍 8개의 중심 오차를 비교했다."
        if ms < self.fork:
            return "파지 목표를 기판 중심에서 Y 방향으로 0.50 mm 옮겼다. 두 경로의 접근 동작은 같다."
        if ms < self.corrected:
            return "2.30초에 경로가 갈린다. 오른쪽은 하강 전에 0.40초 동안 그리퍼 위치를 바로잡는다."
        if ms < 5000:
            return "손가락이 닫히는 방향은 X축이다. Y 방향으로 잘못 잡으면 편차가 그대로 남는다."
        if ms < 9300:
            return "기판을 50 mm 이상 들어 올려 1초간 유지한 뒤 고정된 Y 프레임으로 운반한다."
        if ms < 12000:
            return "기판을 내려놓으면서 여덟 구멍이 대응하는 프레임 축에서 얼마나 벗어나는지 측정한다."
        return "그리퍼가 기판에서 분리되고 30 mm 이상 올라간 뒤 1초간 지지와 정렬을 확인한다."

    def draw(self, renderer, ms, final=False, poster=False):
        canvas = Image.new("RGB", (W, H), PAPER)
        pen = ImageDraw.Draw(canvas)

        def put(x, y, msg, size, color=INK, heavy=False, anchor="lm"):
            text(pen, x, y, msg, size, color, heavy, anchor)

        put(40, 34, "ORESAT     /     PHASE 2     /     CP3", 19, GREEN, True)
        put(1560, 34, "개발용 스크립트 시연    ·    ACT 학습 전    /    MuJoCo", 19, SUB, True, "rm")
        title = ("파지 전 위치 보정으로 기판의 정렬 오차를 줄였다" if final
                 else "태양광 기판 조립에 파지 위치가 미치는 영향")
        put(38, 84, title, 40, INK, True)
        put(40, 138, self.annotation(ms, final), 23, SUB)
        if not final:
            put(1558, 85, f"{ms / 1000:05.2f} s", 33, INK, True, "rm")
            if self.fork <= ms <= self.corrected:
                put(1558, 138, "분기 시점" if ms == self.fork else "0.25배속", 21, GREEN, True, "rm")
        else:
            put(1558, 85, f"정밀 기준  ≤  {self.pair[0].tol:.2f} mm", 26, INK, True, "rm")
        shared = ms <= self.fork
        for side, (rec, col) in enumerate(zip(self.pair, (RED, GREEN))):
            x = (MARGIN, W - MARGIN - PW)[side]
            right = x + PW
            if shared:
                rec = self.pair[0]
            if final:
                label = "정밀 정렬 성공" if side else "정렬 기준 미달"
            elif shared:
                label = "같은 경로로 접근"
            elif side and ms < self.corrected:
                label = "IK 위치 보정"
            else:
                label = rec.label(ms) if ms < rec.end else "판정 완료"
            pen.rounded_rectangle((x, 171, right, 803), radius=13, fill="white", outline=LINE)
            pen.rounded_rectangle((x+18, 187, x+25, 217), radius=3, fill=col)
            put(x+41, 201, ("원래 경로" if not side else "IK 전문가 교정 경로"), 26, INK, True)
            put(right-20, 201, label, 22, col, True, "rm")
            # The poster uses the last boundary before each release to show
            # the grasp. Its numerical result always comes from the full run.
            shot = rec.report["events_ms"]["release"] // 50 * 50 if poster else ms
            if side == 0 or not shared:
                image = self.view(renderer, rec, shot)
            canvas.paste(image, (x, 232))
            if poster:
                pen.rounded_rectangle((x+14, 246, x+213, 283), radius=5, fill=INK)
                put(x+26, 263, f"해제 직전    {shot/1000:.2f}초", 17, PAPER, True)
            if ms >= 9500:
                offset_map(canvas, right, rec.worst(rec.peak_ms if final else ms), rec.tol, side)
            if ms < self.fork:
                caption, value, extent = "그리퍼와 기판의 높이 차이", abs(
                    rec.value(ms, "tcp_z_mm") - rec.value(ms, "part_z_mm")), 300
            elif ms < 9500:
                caption, value, extent = "그리퍼와 기판의 Y축 중심 거리", abs(
                    rec.value(ms, "tcp_y_mm") - rec.value(ms, "part_y_mm")), .6
            else:
                caption, value, extent = ("후퇴 후 최대 중심 오차" if final else "현재 최대 중심 오차",
                                          rec.peak if final else rec.value(ms, "error_mm"), .6)
            put(x+22, 682, caption, 21, SUB, True)
            put(right-22, 677, f"{value:.4f} mm" if extent < 1 else f"{value:.2f} mm",
                32, col, True, "rm")
            left, span, y = x+23, PW-46, 731
            pen.rectangle((left, y-8, left+span, y+8), fill="#e0e9ee")
            end = left + round(span * min(value/extent, 1))
            if value > 0:
                pen.rectangle((left, y-8, end, y+8), fill=col)
            if ms >= 9500:
                limit = left + round(span * rec.tol / extent)
                pen.line((limit, y-18, limit, y+16), fill=INK, width=3)
                put(limit, y+37, f"기준 {rec.tol:.2f}", 18, INK, True)
            else:
                put(left, y+37, "0", 18, SUB)
            for step in (1, 2, 3):
                at = left + round(span * step / 3)
                pen.line((at, y+9, at, y+16), fill=SUB, width=1)
                msg = f"{extent * step / 3:g}" + (" mm" if step == 3 else "")
                put(at, y+37, msg, 18, SUB, anchor="rm" if step == 3 else "mm")

        if final:
            put(40, 851, "초기 파지 목표 편차  Y +0.50 mm     /     분기  2.30초     /     교정 동작  0.40초",
                20, SUB, True)
            put(1560, 849, "두산 A0912    ×    Robotiq 2F-85", 20, SUB, True, "rm")
        else:
            at = lambda t: MARGIN + round((W-2*MARGIN) * t / self.end)
            pen.rectangle((40, 832, 1560, 837), fill=LINE)
            pen.rectangle((40, 832, at(ms), 837), fill=INK)
            pen.rectangle((at(self.fork), 832, at(self.corrected), 837), fill=GREEN)
            pen.ellipse((at(ms)-7, 827, at(ms)+7, 841), fill=INK)
            put(40, 862, "접근", 18, SUB, True)
            put(at(self.fork), 862, "2.30초   분기", 18, GREEN, True, "mm")
            for t, label in ((4200, "파지"), (6000, "상승 유지"), (8000, "운반"),
                             (10600, "정렬 및 안착"), (13000, "후퇴 및 검증")):
                put(at(t), 862, label, 18, SUB, anchor="mm")
        return canvas

    def write(self, output):
        output.mkdir(parents=True, exist_ok=True)
        with ExitStack() as stack:
            renderer = stack.enter_context(mj.Renderer(self.model, PH, PW))
            self.draw(renderer, self.end, final=True, poster=True).save(output / "recovery.png")
            dest = stack.enter_context(av.open(str(output / "recovery.mp4"), "w",
                                              options={"movflags": "+faststart"}))
            stream = dest.add_stream("libx264", rate=FPS)
            stream.width, stream.height, stream.pix_fmt = W, H, "yuv420p"
            stream.options = {"crf": "16", "preset": "fast", "threads": "4"}

            def encode(image, count):
                for _ in range(count):
                    for packet in stream.encode(av.VideoFrame.from_image(image)):
                        dest.mux(packet)

            for ms in range(50, self.end + 1, 50):
                image = self.draw(renderer, ms)
                if ms == self.fork:
                    encode(image, 22)
                elif self.fork < ms <= self.corrected:
                    encode(image, 4)
                else:
                    encode(image, 1)
            encode(self.draw(renderer, self.end, final=True), 4 * FPS)
            for packet in stream.encode():
                dest.mux(packet)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE / "outputs/phase2/cp3/v1")
    parser.add_argument("--out", type=Path, default=HERE / "results/phase2/cp3")
    args = parser.parse_args()
    Comparison(args.root).write(args.out)
