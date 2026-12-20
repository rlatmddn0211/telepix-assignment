"""Render the submission video from the original CP3 and EXP4 MuJoCo logs.

Run with PYTHONPATH=. .venv/bin/python tools/phase2_submission_video.py
Add --with-test100 for the final held-out episode and audited 100-run results.
Requires the local (unpublished) raw episodes and fonts-noto-cjk. The published
MP4 can be viewed without the source logs. Camera and material changes below
are confined to the diagnostic renderer. No new ACT inference is performed.
"""
import argparse
import csv
import os
from collections import Counter
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import av
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from telepix.cp3_raw import check, digest
from telepix.phase2.bench import TARGET
from telepix.phase2.judge import SolarJudge
from telepix.phase2.placements import read
from telepix.phase2.recorder import create, load, signature
from telepix.phase2.video import camera, render
from telepix.phase2.views import font, text

DATA = Path("outputs/phase2")
EXP = DATA / "exp4/val20/exec1_all_exp"
TEST = DATA / "submission/test100"
TRIALS = [
    DATA / "cp3/v1/raw/train_01_00",
    EXP / "raw/act_val_16_00",
    EXP / "raw/act_val_11_00",
    TEST / "raw/act_test_04_01",
]
OUT = Path("results/submission")
W, H, FPS = 1600, 900, 20
LEFT, TOP, BASE = 1092, 88, 784
INK, PANEL, LINE = "#09131f", "#101f31", "#344657"
FG, MUTED = "#f5fafc", "#b9ccdb"
MINT, BLUE, CORAL, GOLD = "#56e5c4", "#87c7ff", "#ff9b7e", "#f8ce88"


def label(p, x, y, s, size=22, color=FG, heavy=True, anchor="lm", width=None):
    limit = width or (x if anchor == "rm" else W-x)
    check(font(size, heavy).getlength(s) <= limit, f"Label overflow {s}")
    text(p, x, y, s, size, color, heavy, anchor)


def progress(z):
    """Part XY displacement projected onto the start-to-goal axis, in percent."""
    origin = z[299, 12:14]
    delta = TARGET - origin
    return 100 * ((z[:, 12:14] - origin) @ delta) / (delta @ delta)


class Witness(SolarJudge):
    """Inspect the actual qualifying timer, including loss of stand contact."""

    def __init__(self, model):
        super().__init__(model)
        self.counts = []

    def update(self, data):
        super().update(data)
        self.counts.append(self._grasp)


class Clip:
    def __init__(self, index, total):
        self.index, self.total = index, total
        self.r, t = load(TRIALS[index])
        self.times, self.qpos, self.z = t["ms"], t["qpos"], t["telemetry"]
        self.end = self.r["elapsed_ms"]
        self.progress = progress(self.z)
        self.color = [MINT, BLUE, BLUE, GOLD][index]

        # Validate every control tick and every millisecond before rendering.
        sim = create(self.r)
        sim.judge = Witness(sim.model)
        for i, request in enumerate(t["request"]):
            check(signature(sim.data) == t["signature"][i], "Different initial state")
            sim.advance(request)
        self.counts = np.asarray(sim.judge.counts)
        check(sim.ms == self.end == self.times[-1]
              and signature(sim.data) == t["signature"][-1]
              and np.array_equal(sim.telemetry, self.z)
              and sim.finish()["events_ms"] == self.r["events_ms"], "Trace changed")
        check(self.r["failure"] == [None, "slip", "no_grasp", "collision"][index]
              and self.r["success"] == (index == 0), "Unexpected outcome")
        if index == 1:
            check(self.z[-1, 2] == 0 and self.z[-1, 4] == 0
                  and round(max(self.progress), 2) == 95.66, "Unexpected transfer")
        if index == 2:
            check(max(self.counts) == 88, "Unexpected grasp duration")
        if index == 3:
            contacts = [c for c in sim.data.contact
                        if set(c.geom) == {sim.model.geom(k).id for k in ("right_pad1", "pcb")}]
            check(contacts and all(abs(c.frame[2]) > .99 for c in contacts)
                  and self.r["split"] == "test" and self.r["policy"] == read(TEST / "config.json"),
                  "Unexpected pad contact")
            self.side = (self.z[:, 1] - 2 * sim.model.geom("pcb").size[0] * 1000) / 2
            self.offset = np.abs(self.z[:, 9] - self.z[:, 12])
        print("Verified", self.r["id"], self.end, "ms", flush=True)
        self.model = sim.model
        self.data = mj.MjData(self.model)
        presentation_lighting(self.model)

    def pose(self, k):
        self.data.qpos[:] = self.qpos[k]
        self.data.time = self.times[k] / 1000
        mj.mj_fwdPosition(self.model, self.data)
        return self.data.body("part").xpos.copy()

    def cover(self, renderer):
        xyz = self.pose(158)
        angle = 126
        rad = np.deg2rad(angle)
        look = xyz + [-.078*np.sin(rad), .078*np.cos(rad), .012]
        shot = render(renderer, self.data, camera(look, .313, angle, -19))
        ramp = np.clip((np.arange(W) - 325) / 675, 0, 1)
        alpha = np.uint8(255 * ramp * ramp * (3 - 2*ramp))
        mask = Image.fromarray(np.broadcast_to(alpha, (H, W)))
        im = Image.composite(shot, Image.new("RGB", (W, H), INK), mask)
        p = ImageDraw.Draw(im)
        p.rectangle((76, 96, 147, 102), fill=MINT)
        label(p, 170, 98, "ROBOT LEARNING     /     MuJoCo", 23, MINT)
        label(p, 72, 274, "OreSat", 111)
        label(p, 72, 403, "태양광 기판 조립", 83)
        label(p, 77, 528, "IK 전문가 시연과 ACT 자율 실행 비교", 36, FG, False)
        label(p, 77, 602, "폭 83 mm 기판을 Y 프레임에 정렬하고 안착시키기", 27, MUTED, False)
        label(p, 77, 785, "DOOSAN   A0912      /      ROBOTIQ   2F-85", 25, MINT)
        return im

    def view(self, ms, xyz):
        # Straight cuts between views. Only the camera tracks the measured pose.
        if ms < 2200:
            if self.index == 0:
                return camera([.32, 0, .36], 1.89, 116, -20)
            return camera([.56, -.035, .171], .735, 135, -28)
        if self.index == 3:
            if ms < 2850:
                return camera(xyz + [0, 0, .029], .215, 90, -10)
            return camera(xyz + [.0415, 0, .006], .093, 75, -8)
        if ms < 5800:
            close = self.index == 2
            return camera(xyz + [0, 0, .018], .218 if close else .268,
                          98 if close else 110, -10 if close else -16)
        if ms < 8750:
            return camera(xyz + [0, 0, .01], .352, 138, -24)
        if ms < 11500:
            return camera([.60, .12, .076], .262, 106, -12)
        return camera([.60, .12, .073], .29, 118, -28)

    def caption(self, ms):
        if self.index == 3:
            if ms < self.end:
                return "최종 시험", "학습과 검증에 쓰지 않은 기판 위치에서 그리퍼 중심과 기판 중심의 X축 편차를 측정합니다."
            excess = self.offset[-1] - self.side[-1]
            return "상면 충돌", (f"X축 편차가 한쪽 여유보다 {excess:.2f} mm 큽니다. "
                             "오른쪽 패드가 기판 윗면에 닿았습니다.")
        if ms == self.end:
            if self.index == 0:
                error = self.r["max_verify_error_mm"]
                return "전문가 성공", f"후퇴 후 1초간 장착 구멍 8개의 최대 평면 오차는 {error:.4f} mm로, 기준 0.05 mm 이내입니다."
            if self.index == 1:
                peak = max(self.progress)
                return "운반 실패", f"수평 진행률은 최대 {peak:.2f}%였습니다. 안착 전 왼쪽 패드 하중이 0 N으로 떨어졌습니다."
            return "파지 실패", f"받침대에서 양쪽 하중이 이어진 시간은 최장 {max(self.counts)} ms입니다. 100 ms를 채우기 전에 기판이 들렸습니다."
        if self.index == 2:
            return "파지 조건", "기판이 받침대에 닿은 상태에서 양쪽 패드에 100 ms 연속으로 하중이 걸려야 합니다."
        if ms < 2200:
            if self.index == 0:
                return "작업 목표", "청록색 태양광 기판을 집어 오른쪽 Y 프레임에 올리고 장착 구멍 8개를 맞춥니다."
            return "자율 실행", "ACT가 매초 20번 동작을 예측하고, 같은 시점에 대한 여러 예측을 가중 평균합니다."
        if ms < 4300:
            if self.index == 0:
                return "측면 파지", "그리퍼를 최대로 열면 기판 양쪽에 약 1.06 mm씩 여유가 생깁니다."
            return "측면 파지", "받침대 위에서 두 패드에 연속으로 하중이 걸리는 시간을 측정합니다."
        if ms < 6400:
            return "상승과 유지", "기판을 시작점보다 50 mm 이상 들어 올려 1초간 유지합니다."
        if self.index == 1:
            return "프레임 접근", "수평 진행률은 기판이 출발점에서 목표 방향으로 이동한 비율입니다."
        if ms < 8800:
            return "수평 운반", "양쪽 패드에 하중을 유지한 채 Y 프레임 위로 기판을 옮깁니다."
        if ms < 11100:
            return "정렬과 안착", "장착 구멍을 맞추고 프레임이 기판의 무게를 지탱할 때까지 내립니다."
        return "해제와 후퇴", "패드를 열고 그리퍼를 30 mm 이상 들어 올린 뒤 정렬 오차를 검사합니다."

    def instrumentation(self, p, ms):
        z = self.z[ms-1]
        early = self.index == 2
        span = 500 if early else 2000
        signal = self.counts if early else self.z[:, 2:4].min(axis=1)
        scale, peak = (100, "100") if early else (1.6, "1.6")
        title = "받침대 위 양측 하중 지속 시간  ·  ms" if early else "두 패드 중 더 작은 하중  ·  N"
        if self.index == 3:
            title = "X축 중심 편차  ·  mm"
            span = 1000
            signal = self.offset
            scale = max(2, int(np.ceil(signal[max(0, ms-span):ms].max())))
            peak = str(scale)
            label(p, 1562, 443, "한쪽 여유", 17, GOLD, True, "rm")
            p.line((1435, 444, 1470, 444), fill=GOLD, width=2)
        label(p, 1124, 443, title, 21, FG, width=440)
        x0, x1, y0, y1 = 1172, 1563, 480, 561
        for y, name in [(y0, peak), (y1, "0")]:
            p.line((x0, y, x1, y), fill=LINE, width=2)
            label(p, x0-13, y, name, 17, MUTED, False, "rm")
        if self.index == 3:
            ref = round(y1 - self.side[ms-1]*(y1-y0)/scale)
            p.line((x0, ref, x1, ref), fill=GOLD, width=2)
        label(p, x0, 580, f"−{span/1000:g}초", 16, MUTED, False)
        label(p, x1, 580, "현재", 16, MUTED, False, "rm")
        ticks = np.arange(max(1, ms-span), ms+1)
        xs = np.rint(x1 - (ms-ticks)*(x1-x0)/span).astype(int)
        ys = np.rint(y1 - signal[ticks-1]*(y1-y0)/scale).astype(int)
        p.line(list(zip(xs.tolist(), ys.tolist())), fill=MINT, width=3)
        y = int(ys[-1])
        p.ellipse((x1-5, y-5, x1+5, y+5), fill=MINT)
        p.line((1124, 674, 1563, 674), fill=LINE)
        height = z[7] if abs(z[7]) >= .005 else 0
        if self.index == 0:
            error = f"{z[8]:.4f}" if z[8] < 1 else f"{z[8]:.2f}"
            item = "구멍 최대 오차", error + " mm"
        elif self.index == 1:
            item = "수평 진행률", f"{self.progress[ms-1]:.2f}%"
        elif self.index == 3:
            item = "X축 중심 편차", f"{self.offset[ms-1]:.2f} mm"
        else:
            item = "최장 지속 시간", f"{max(self.counts[:ms])} ms"
        metrics = [("왼쪽 패드", f"{z[2]:.3f} N"), ("오른쪽 패드", f"{z[3]:.3f} N"),
                   ("기판 상승량", f"{height:.2f} mm"), item]
        if self.index == 3:
            metrics[2] = ("한쪽 여유", f"{self.side[ms-1]:.2f} mm")
        for i, (name, value) in enumerate(metrics):
            x, y = 1124+231*(i%2), 612+91*(i//2)
            label(p, x, y, name, 18, MUTED, False, width=215)
            color = GOLD if i == 2 and self.index == 3 else FG
            label(p, x, y+34, value, 28, MINT if i == 3 else color, width=215)

    def frame(self, large, small, k):
        ms = int(self.times[k])
        final = ms == self.end
        xyz = self.pose(k)
        im = Image.new("RGB", (W, H), INK)
        p = ImageDraw.Draw(im)
        p.rectangle((LEFT, TOP, W, BASE), fill=PANEL)
        im.paste(render(large, self.data, self.view(ms, xyz)), (0, TOP))
        wide = camera([.60, 0, .095], .60, 159, -34)
        im.paste(render(small, self.data, wide), (LEFT, TOP))
        p.line((LEFT, TOP, LEFT, BASE), fill=LINE, width=2)
        name = "IK 전문가 시연" if self.index == 0 else "ACT 자율 실행"
        split = "test100" if self.index == 3 else "val20"
        tag = "학습용 시연" if self.index == 0 else f"Base 300K   ·   Temporal Ensemble   ·   {split}"
        label(p, 38, 42, f"0{self.index+1}   /   0{self.total}", 23, self.color)
        label(p, 174, 42, name, 32)
        label(p, 423, 43, tag, 21, MUTED, False, width=460)
        label(p, 1050, 42, self.r["placement_id"], 22, self.color, True, "rm")
        label(p, 1123, 42, "종료 화면" if final else "실시간  1×", 22, MUTED)
        label(p, W-37, 42, f"{ms/1000:.3f} s", 29, FG, True, "rm")
        p.line((0, BASE, W, BASE), fill=LINE, width=4)
        p.line((0, BASE, round(W*ms/self.end), BASE), fill=self.color, width=4)
        self.instrumentation(p, ms)
        heading, message = self.caption(ms)
        color = CORAL if final and self.index else self.color
        label(p, 37, 839, heading, 33, color, width=238)
        p.line((273, 823, 273, 860), fill=LINE, width=2)
        label(p, 309, 840, message, 26, FG, False, width=1266)
        return im

    def frames(self):
        if self.index == 0:
            with mj.Renderer(self.model, H, W) as renderer:
                cover = self.cover(renderer)
                cover.save(OUT / "poster.jpg", quality=96, subsampling=0)
                yield cover, 75
        with (mj.Renderer(self.model, BASE-TOP, LEFT) as large,
              mj.Renderer(self.model, 318, W-LEFT) as small):
            for k in range(1, len(self.times)):
                hold = (75, 90, 90, 90)[self.index] if self.times[k] == self.end else 1
                yield self.frame(large, small, k), hold


def presentation_lighting(m):
    # Increase silhouette contrast and distinguish the CAD meshes in close-ups.
    m.vis.headlight.ambient[:] = [.36, .37, .4]
    m.vis.headlight.diffuse[:] = .45
    m.light_diffuse[0] *= .497
    m.light_diffuse[1] *= .73
    m.light_diffuse[2] *= 1.344
    m.vis.quality.shadowsize = 4096
    m.mat("black").rgba[:3] = [.32, .37, .44]
    m.mat("ceramic").rgba[:3] = [.65, .69, .74]
    m.mat("gray").rgba[:3] = [.70, .73, .76]
    m.mat("bench").rgba[:3] = [.106, .14, .193]
    m.geom_rgba[0, :3] = [.12, .18, .24]
    m.geom("visual_frame_y").rgba[:3] = [.63, .58, .47]
    m.geom("visual_solar_pcb").rgba[:3] = [.045, .64, .57]
    m.geom("support").rgba[:3] = [.23, .29, .36]
    m.geom("floor").rgba[:3] = [.10, .14, .19]
    m.vis.global_.fovy = 32


def test_metrics(validation):
    """Bind the 100 episodes to the frozen policy, test split and audited report."""
    cfg = read(TEST / "config.json")
    report = read(OUT / "test100/metrics.json")
    trials = OUT / "test100/trials.csv"
    split = OUT / "splits/test.json"
    check(cfg["subset"] == "test100" and report["config"] == cfg
          and all(cfg[k] == validation[k] for k in
                  ("checkpoint", "arm", "steps", "execute", "ensemble", "decay", "stats"))
          and report["exact_replays"] == report["request_checks"] == report["attempts"] == 100
          and report["trials_sha256"] == digest(trials) and cfg["split_sha256"] == digest(split),
          "Expected the completed test100 report for this policy")
    with trials.open(newline="") as f:
        rows = list(csv.DictReader(f))
    placements = {r["placement_id"]: r for r in read(split)}
    check(len(placements) == len(rows) == 100 and set(placements) ==
          {row["placement_id"] for row in rows}, "Missing test trials")
    hits, failures = Counter(), Counter()
    for row in rows:
        name = row["placement_id"]
        folder = TEST / "raw" / f"act_{name}"
        r, trace = load(folder)
        check(digest(folder / "audit.json") == row["audit_sha256"] and r["policy"] == cfg
              and all(r[k] == v for k, v in placements[name].items()), "Test audit mismatch")
        hits.update(r["events_ms"].keys())
        hits["near"] += int(progress(trace["telemetry"]).max() >= 90)
        hits["success"] += int(r["success"])
        failures[r["failure"] or "success"] += 1
    check(all(hits[key] == report["reached"][key] for key in ("grasp", "hold", "seat"))
          and hits["success"] == report["successes"] and failures == report["reasons"],
          "Recomputed results differ from report")
    return hits, failures


def scorecard(test=False):
    cfg = read(EXP / "config.json")
    check(cfg["subset"] == "val20" and cfg["execute"] == 1 and cfg["ensemble"] == "all_exp"
          and cfg["steps"] == 300000 and cfg["arm"] == "base"
          and len(set(cfg["placements"])) == len(cfg["placements"]) == 20, "Wrong experiment")
    hits, failures = Counter(), Counter()
    if test:
        hits, failures = test_metrics(cfg)
    else:
        for trial in cfg["placements"]:
            r, trace = load(EXP / "raw" / f"act_{trial}")
            check(r["placement_id"] == trial and r["split"] == "val", "Wrong validation trial")
            hits.update(r["events_ms"].keys())
            hits["near"] += int(progress(trace["telemetry"]).max() >= 90)
            hits["success"] += int(r["success"])
            failures[r["failure"]] += 1
        check(hits["seat"] == hits["success"] == 0, "Outcome changed")
    n = 100 if test else 20
    print("test100" if test else "val20", hits, failures, flush=True)
    im = Image.new("RGB", (W, H), INK)
    p = ImageDraw.Draw(im)
    accent = GOLD if test else BLUE
    subset = "test100" if test else "val20"
    label(p, 78, 83, "ACT    /    BASE 300K    /    TEMPORAL ENSEMBLE", 23, accent)
    label(p, 1520, 83, f"{subset}      ·      exec1_all_exp", 23, accent, True, "rm")
    heading = (f"최종 시험 100회 중 정밀 조립 성공 {hits['success']}회" if test
               else "검증 배치 20개에서 어디까지 진행했을까?")
    label(p, 76, 190, heading, 57)
    p.line((78, 267, 1522, 267), fill=LINE, width=2)
    stages = [("grasp", "파지 확인"), ("hold", "50 mm 이상 1초 유지"),
              ("near", "수평 진행률 90% 도달"), ("seat", "프레임 안착"), ("success", "정밀 조립 성공")]
    for j, (key, name) in enumerate(stages):
        y = 338 + j*78
        value = hits[key]
        label(p, 79, y, name, 29, FG, False)
        for i in range(n):
            x = 492 + round(i*880/n)
            w = 6 if test else 35
            p.rectangle((x, y-16, x+w, y+16), fill=MINT if i < value else "#213548")
        label(p, 1516, y, f"{value}회", 34, FG if value else CORAL, True, "rm")
    p.line((78, 718, 1522, 718), fill=LINE, width=2)
    labels = [("no_grasp", "파지 확인 전 상승"), ("slip", "안착 전 하중 상실"),
              ("drop", "받침대 재접촉"), ("collision", "충돌"), ("unstable_seat", "안착 미달")]
    show = [(k, s) for k, s in labels if failures[k]]
    check(sum(failures[k] for k, _ in show) + hits["success"] == n, "Unexpected failure class")
    label(p, 79, 797, "실패 원인", 29, CORAL)
    reason = "    /    ".join(f"{s} {failures[k]}회" for k, s in show)
    label(p, 267, 797, reason, 25, width=1250)
    return im


def run(with_test100=False):
    OUT.mkdir(parents=True, exist_ok=True)
    final = OUT / "assembly.mp4"
    tmp = final.with_suffix(".tmp.mp4")
    validation = scorecard()
    test = scorecard(test=True) if with_test100 else None
    count = 0
    with av.open(str(tmp), "w", options={"movflags": "+faststart"}) as movie:
        stream = movie.add_stream("libx264", rate=FPS)
        stream.width, stream.height, stream.pix_fmt = W, H, "yuv420p"
        stream.options = dict(crf="16", preset="fast", threads="4", g="40")

        def append(image, repeat):
            nonlocal count
            for _ in range(repeat):
                count += 1
                for packet in stream.encode(av.VideoFrame.from_image(image)):
                    movie.mux(packet)

        total = 4 if with_test100 else 3
        for index in range(total):
            for image, repeat in Clip(index, total).frames():
                append(image, repeat)
            print("Encoded", count, "frames", flush=True)
            if index == 2:
                append(validation, 135)
        if with_test100:
            append(test, 160)
        for packet in stream.encode():
            movie.mux(packet)
    with av.open(str(tmp)) as src:
        video = src.streams.video[0]
        check(video.name == "h264" and video.pix_fmt == "yuv420p" and video.average_rate == FPS
              and video.width == W and video.height == H and len(src.streams) == 1
              and sum(1 for _ in src.decode(video=0)) == count, "Invalid MP4")
    data = tmp.read_bytes()
    check(0 < data.find(b"moov") < data.find(b"mdat") and len(data) < 10000000, "Delivery format")
    tmp.replace(final)
    print(final, count, "frames", count/FPS, "seconds", len(data), "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-test100", action="store_true",
                        help="Include the final locked test episode and 100-run report")
    run(parser.parse_args().with_test100)
