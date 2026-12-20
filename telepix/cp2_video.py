"""Render CP2 telemetry from recorded states, without running the controller again."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import av
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from .control import PERIOD
from .demo import font
from .expert import Episode, Frame, STAGES
from .task import SOCKET, make_model

FPS = round(1 / PERIOD)
INK, MINT, WHITE, MUTED = "#101b29", "#66e6c5", "#f2f6fb", "#afc0d4"
LABELS = ("Settle", "Approach", "Descend", "Close fingers", "Check grip",
          "Lift", "Hold", "Transfer", "Align", "Insert", "Release", "Retreat", "Verify")


def load_trial(path):
    report = json.loads(path.read_text())
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as archive:
        values = dict(archive)
    actions = values.pop("action")
    if len(actions) + 1 != len(values["time"]):
        raise ValueError(f"Invalid action alignment in {path}")
    frames = [Frame(action=action, **{k: v[i] for k, v in values.items()})
              for i, action in enumerate([*actions, None])]
    return Episode(report, frames)


def _render(renderer, data, camera):
    renderer.update_scene(data, camera=camera)
    return Image.fromarray(renderer.render())


def dashboard(data, frame, report, primary, inset):
    """Simultaneous external, overview and wrist views."""
    width, height = (1600, 900) if inset else (640, 536)
    page = Image.new("RGB", (width, height), INK)
    draw = ImageDraw.Draw(page)

    def text(x, y, value, size, color=WHITE, face="-Bold", anchor="lm"):
        draw.text((x, y), value, fill=color, font=font(size, face), anchor=anchor)

    index = STAGES.index(frame.stage)
    stage = LABELS[index]
    accent = MINT
    if frame.action is None:
        stage = "PASS" if report["success"] else "FAIL  /  " + report["failure"]
        accent = MINT if report["success"] else "#ff9a75"
    main = _render(primary, data, "external")
    x, y = report["xy_mm"]
    if not inset:
        page.paste(main, (0, 56))
        text(18, 28, f"({x:.0f}, {y:.0f}) mm", 18, MUTED)
        text(320, 28, stage, 19, accent, anchor="mm")
        text(622, 28, f"{frame.time:05.2f} s", 18, WHITE, "Mono", "rm")
        return page

    page.paste(main, (0, 78))
    for name, pos in (("overview", 78), ("wrist", 446)):
        page.paste(_render(inset, data, name), (1104, pos))
        draw.rectangle((1104, pos, 1228, pos+32), fill=INK)
        text(1116, pos+16, name.upper(), 15, MUTED)
    draw.rectangle((1102, 78, 1105, 814), fill=INK)
    draw.line((1104, 446, 1600, 446), fill=INK, width=3)
    draw.rectangle((30, 20, 36, 56), fill=MINT)
    text(56, 39, "CP 02", 23, MINT)
    text(174, 38, "Pin insertion", 30)
    text(518, 39, f"{index+1:02d} / 13", 20, MUTED, "Mono")
    text(645, 39, stage, 23, accent)
    text(1130, 39, "A0912  +  2F-85", 20, MUTED)
    text(1568, 39, f"{frame.time:05.2f} s", 24, WHITE, "Mono", "rm")
    draw.rectangle((0, 814, 1599, 817), fill="#324053")
    draw.rectangle((0, 814, round(1599*frame.time/report["duration_s"]), 817), fill=accent)
    # Height below the mouth is not an insertion when the pin is elsewhere.
    depth = f"{1000*frame.depth:.2f} mm" if frame.radial <= .003 and frame.depth >= 0 else "—"
    fields = [
        (30, "JAW OPENING", f"{1000*frame.gap:.1f} mm"),
        (273, "PAD LOADS   L / R", f"{frame.left:.1f} / {frame.right:.1f} N"),
        (610, "PIN TIP HEIGHT", f"{1000*(SOCKET[2]-frame.depth):.2f} mm"),
        (865, "AXIS OFFSET", f"{1000*frame.radial:.2f} mm"),
        (1118, "INSERTION", depth),
        (1378, "TILT", f"{frame.tilt:.3f}°"),
    ]
    for x, label, value in fields:
        text(x, 842, label, 15, MUTED)
        text(x, 873, value, 23, WHITE, "Mono-Bold")
    return page


def record(model, episode, path, full=True):
    """Render copies only. The last second freezes the terminal outcome."""
    data = mj.MjData(model)
    with ExitStack() as stack:
        h, w = (736, 1104) if full else (480, 640)
        primary = stack.enter_context(mj.Renderer(model, h, w))
        inset = stack.enter_context(mj.Renderer(model, 368, 496)) if full else None
        output = stack.enter_context(av.open(str(path), "w", options={"movflags": "+faststart"}))
        stream = output.add_stream("libx264", rate=FPS)
        stream.width, stream.height = (1600, 900) if full else (640, 536)
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "17", "preset": "fast"}
        for sample in episode.frames:
            data.qpos[:] = sample.qpos
            data.qvel[:] = sample.qvel
            data.time = sample.time
            mj.mj_fwdPosition(model, data)
            image = dashboard(data, sample, episode.report, primary, inset)
            if full and sample.time == (7.95 if episode.report["success"] else 4.5):
                image.save(path.with_suffix(".png"))
            for _ in range(FPS if sample.action is None else 1):
                output.mux(stream.encode(av.VideoFrame.from_image(image)))
        output.mux(stream.encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    model = make_model()
    for path in sorted(args.directory.glob("case_*.json")):
        episode = load_trial(path)
        print(f"Rendering {path.stem}", flush=True)
        record(model, episode, path.with_suffix(".mp4"),
               full=path.stem == "case_01" or not episode.report["success"])
