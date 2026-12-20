"""Post-hoc CP5 Y observability control. No ACT updates or new acceptance labels.

Inputs of the estimator are one wrist RGB frame and six measured joints.
It uses known wrist calibration and an axis-aligned 100 mm cyan board on a
fixed 46 mm stand. It never receives the board's XY, segmentation or depth.
"""
from pathlib import Path
import csv
import json

import mujoco as mj
import numpy as np

from telepix.cp3_raw import check, digest, write_json
from telepix.robot import reset
from telepix.phase2.bench import SOLAR, TOP, make_bench
from telepix.phase2.cp5_confirm import ORIGINAL_SHA, RESERVE_SHA
from telepix.phase2.cp5_observe import signed
from telepix.phase2.cp5_sources import PARENTS, NORMALS, ROOT
from telepix.phase2.placements import read

OUT = Path("results/phase2/cp5/y_axis")
RESERVE = ROOT.parent/"reserve_v1"
DECISIONS = ROOT/"diagnostics/observe/results.json"


class Wrist:
    def __init__(self):
        self.model = make_bench(SOLAR, rail_height=-3)
        self.data = reset(self.model)
        self.f = 120/np.tan(np.deg2rad(self.model.camera("wrist").fovy[0]/2))

    def infer(self, image, q):
        check(image.shape == (240, 320, 3) and image.dtype == np.uint8 and q.shape == (6,)
              and np.all(np.isfinite(q)), "Expected one wrist image and six joints")
        self.data.qpos[:6] = q
        mj.mj_forward(self.model, self.data)
        tcp = self.data.site("tcp").xpos*1000
        cam = self.data.camera("wrist")
        origin = cam.xpos*1000
        rot = cam.xmat.reshape(3, 3)

        # The top of the far edge and bottom of the near edge are the
        # silhouette limits. Local red contrast provides fractional coverage
        # for antialiased pixels. Use the median to handle cutouts and pads.
        red, green, blue = np.moveaxis(image.astype(float), -1, 0)
        cyan = (red < .22*green) & (green > 70) & (blue >= green)
        u, = np.where(cyan.sum(axis=0) > 12)
        if len(u) < 12:
            raise ValueError("No reliable cyan support")
        estimates = []
        for direction, z in ((-1, TOP+2*SOLAR.half_height), (1, TOP)):
            edge = (cyan[:,u].argmax(0) if direction < 0 else
                    239 - cyan[::-1,u].argmax(0))
            good = (edge > 2) & (edge < 237)
            x, y = u[good], edge[good]
            bg = red[y+2*direction,x]
            fg = red[y-direction,x]
            use = bg-fg > 20
            if use.sum() < 10:
                raise ValueError("Insufficient edge contrast")
            cover = sum(np.clip((bg-red[y+j*direction,x])/np.maximum(1.,bg-fg),0,1)
                        for j in (0,1))
            v = y + direction*(cover-.5)
            rays = np.stack((x-159.5,119.5-v,np.full(len(v),-self.f)), axis=1) @ rot.T
            world_y = origin[1]+rays[:,1]*(z-origin[2])/rays[:,2]
            estimates.append(float(np.median(world_y[use])-direction*50.-tcp[1]))
        return estimates


def evaluate(row, reserve, wrist):
    pid, ms, source = row["placement_id"],row["ms"],row["source"]
    act = source == "policy"
    if reserve:
        base = RESERVE/("parents" if act else "normals")
    else:
        base = PARENTS if act else NORMALS
    folder = base/"raw"/(("act_" if act else "")+pid)
    hashes = read(folder/"audit.json")["files"]
    for name in ("trace.npz","wrist.npy"):
        check(digest(folder/name) == hashes[name], "Changed trace or RGB")
    with np.load(folder/"trace.npz") as f:
        j, = np.flatnonzero(f["rgb_ms"] == ms)
        i, = np.flatnonzero(f["ms"] == ms)
        state = f["state"][i].astype("f4")
        trace = f["telemetry"][ms-1]
    image = np.load(folder/"wrist.npy",mmap_mode="r")[j]
    far, near = wrist.infer(image,state[:6])
    guess = (far+near)/2
    actual = float(trace[13]-trace[10])
    check(signed(actual) == row["label"], "Wrong label or camera time")
    return dict(bank="reserve" if reserve else "train", placement_id=pid, source=source,
                ms=ms, gap_mm=float(trace[1]), h_mm=float(trace[11]-trace[14]),
                target_y_mm=actual, far_mm=far, near_mm=near, estimate_y_mm=guess,
                error_mm=guess-actual, actual=row["label"], probe=row["predicted"],
                geometric=signed(guess))


def cohort(reserve):
    if reserve:
        report = read(RESERVE/"observe/results.json")
        check(report["protocol_sha256"] == RESERVE_SHA == digest(RESERVE/"protocol.json")
              and report["original_sha256"] == ORIGINAL_SHA, "Wrong confirmation cohort")
        return [r for r in report["predictions"] if r["decision"]=="A_y" and r["mode"]=="rgb_state"]
    check(digest(DECISIONS)==ORIGINAL_SHA, "Changed original")
    return read(DECISIONS)["decisions"]["A_y"]["rgb_state"]["predictions"]


def metrics(data):
    abs_err = np.abs([r["error_mm"] for r in data])
    counts = {}
    for key in ("minus","nominal","plus"):
        part = [r for r in data if r["actual"] == key]
        counts[key] = {method:sum(r["actual"]==r[method] for r in part)
                       for method in ("geometric","probe")}
        counts[key]["n"] = len(part)
    return dict(n=len(data), by_label=counts, mae_mm=float(abs_err.mean()),
                max_error_mm=float(abs_err.max()), median_error_mm=float(np.median(abs_err)),
                recovered=[r["placement_id"] for r in data if r["geometric"]==r["actual"]!=r["probe"]],
                new_errors=[r["placement_id"] for r in data if r["probe"]==r["actual"]!=r["geometric"]])


def main():
    wrist = Wrist()
    rows = [evaluate(row,flag,wrist) for flag in (False,True) for row in cohort(flag)]
    results = {}
    for flag,n in (("train",40),("reserve",19)):
        for role in ("policy","expert"):
            group=[r for r in rows if r["bank"]==flag and r["source"]==role]
            check(len({r["placement_id"] for r in group}) == len(group) == n,"Bad coverage")
            results[flag+"_"+role]=metrics(group)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"rgb_geometry.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(OUT/"rgb_geometry.json",dict(analysis_only=True, results=results,
               source_sha256=ORIGINAL_SHA, code_sha256=digest(Path(__file__))))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
