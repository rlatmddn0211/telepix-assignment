"""Review three synchronized raw expert demonstrations. No overlays in the dataset."""

import argparse
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

from .cp3_raw import INIT, CAMS, verify_files, load_trace
from .demo import font

INK, CARD, TEXT, MUTED, GREEN = "#101b29", "#1c2c3e", "#f2f6fb", "#afc0d4", "#66e6c5"


def review(root, out):
    subset = json.loads((root/"index/train10.json").read_text())
    samples = []
    for cell in (0, 12, 24):
        folder = root / "raw" / next(i for i in subset if i.startswith(f"train_{cell:02d}_"))
        verify_files(folder)
        report, trace = load_trace(folder)
        images = [np.load(folder/f"{k}.npy", mmap_mode="r") for k in CAMS]
        samples.append((report, trace, images))
    count = max(len(t["action"]) for _, t, _ in samples) - INIT
    out.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(out), "w", options={"movflags": "+faststart"}) as video:
        stream = video.add_stream("libx264", rate=20)
        stream.width, stream.height = 1536, 1024
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "16", "preset": "fast", "threads": "4"}
        for j in range(count):
            page = Image.new("RGB", (1536, 1024), INK)
            draw = ImageDraw.Draw(page)

            def label(x, y, value, size, color=TEXT, face="-Bold", anchor="lm"):
                draw.text((x, y), value, font=font(size, face), fill=color, anchor=anchor)

            draw.rectangle((32, 28, 38, 60), fill=GREEN)
            label(55, 44, "CP 03", 24, GREEN)
            label(178, 44, "Expert demonstrations", 34)
            label(770, 44, "A0912   +   2F-85     /     20 Hz", 21, MUTED)
            label(1504, 44, f"Frame {j+1:03d} / {count}    {j/20:05.2f} s", 22, TEXT, "Mono", "rm")
            for col, (row, trace, views) in enumerate(samples):
                x = 32 + col*496
                k = min(j+INIT, len(trace["action"])-1)
                px, py = row["xy_mm"]
                draw.rounded_rectangle((x, 92, x+480, 983), 12, fill=CARD)
                label(x+16, 122, f"Cell {row['cell']:02d}", 21)
                label(x+464, 122, f"({px:.1f}, {py:.1f}) mm", 20, MUTED, "Mono", "rm")
                for y, name, view in zip((154, 518), ("EXTERNAL", "WRIST"), views, strict=True):
                    page.paste(Image.fromarray(view[k]).resize((480, 360), Image.Resampling.BILINEAR), (x, y))
                    draw.rectangle((x, y, x+112, y+29), fill=INK)
                    label(x+10, y+15, name, 14, MUTED)
                label(x+15, 908, str(trace["stage"][k]).capitalize(), 23, GREEN)
                label(x+464, 908, f"Gap  {1000*trace['gap'][k]:4.1f} mm", 19, TEXT, "Mono", "rm")
                label(x+15, 952, "Closure target", 18, MUTED, "")
                w = int(round(212*trace["action"][k, 6]))
                draw.rectangle((x+176, 946, x+388, 958), fill=INK)
                if w:
                    draw.rectangle((x+176, 946, x+176+w, 958), fill=GREEN)
                label(x+464, 952, f"{trace['action'][k, 6]:.2f}", 18, TEXT, "Mono", "rm")
            draw.rectangle((32, 1001, 32+round(1472*(j+1)/count), 1005), fill=GREEN)
            if j == 148:
                page.save(out.with_suffix(".png"))
            video.mux(stream.encode(av.VideoFrame.from_image(page)))
        video.mux(stream.encode())
    with av.open(str(out)) as saved:
        if sum(1 for _ in saved.decode(video=0)) != count:
            raise RuntimeError("Incomplete video")
    print(f"{out}: {count} frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    review(args.root, args.out)
