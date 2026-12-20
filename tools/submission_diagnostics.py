"""Derive descriptive metrics from frozen 1 kHz traces without changing scoring."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def describe(row, trace):
    def value(x):
        return round(float(x), 5)

    t = dict(zip(trace["telemetry_columns"].tolist(), trace["telemetry"].T, strict=True))
    if len(t["ms"]) != int(row["elapsed_ms"]) or t["ms"][299] != 300:
        raise ValueError(f"Unexpected timeline for {row['placement_id']}")
    # Positive load on the stand is a diagnostic proxy. The judge checks
    # contact with the stand, even when the instantaneous normal force is zero.
    loaded = (t["left_N"] > 0) & (t["right_N"] > 0) & (t["start_N"] > 0)
    edge = np.flatnonzero(np.diff(np.r_[False, loaded[300:], False].astype(int)))
    longest = int((edge[1::2] - edge[::2]).max(initial=0))
    xy = np.column_stack((t["part_x_mm"], t["part_y_mm"]))
    xoffset = abs(t["tcp_x_mm"][-1] - t["part_x_mm"][-1])
    gap = t["gap_mm"][-1]
    record = dict(placement_id=row["placement_id"], terminal=row["terminal"],
                  max_stand_and_pad_load_ms=longest, end_gap_mm=value(gap),
                  end_x_offset_mm=value(xoffset), end_x_margin_mm=value((gap-83)/2 - xoffset),
                  end_left_N=value(t["left_N"][-1]), end_right_N=value(t["right_N"][-1]),
                  end_lift_mm=value(t["lift_mm"][-1]), max_progress_pct=None,
                  nearest_xy_mm=None, nearest_time_ms=None, lift_at_nearest_mm=None)
    if row["hold_ms"]:
        start = int(row["hold_ms"]) - 1
        target = np.array([600., 120.])
        direction = target - xy[299]
        projection = (xy[start:] - xy[299]) @ direction / (direction @ direction)
        distance = np.linalg.norm(xy[start:] - target, axis=1)
        idx = start + int(distance.argmin())
        record.update(max_progress_pct=value(100*projection.max()),
                      nearest_xy_mm=value(distance.min()), nearest_time_ms=idx+1,
                      lift_at_nearest_mm=value(t["lift_mm"][idx]))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path,
                        default=Path("outputs/phase2/submission/test100/raw"))
    parser.add_argument("--report", type=Path, default=Path("results/submission/test100"))
    args = parser.parse_args()
    with (args.report / "trials.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 100 or len({r["placement_id"] for r in rows}) != 100:
        raise ValueError("Expected all 100 test placements")
    records = []
    for row in rows:
        folder = args.raw / ("act_" + row["placement_id"])
        if digest(folder / "audit.json") != row["audit_sha256"]:
            raise ValueError(f"Trial differs from report in {folder}")
        if digest(folder / "trace.npz") != json.loads((folder / "audit.json").read_text())["files"]["trace.npz"]:
            raise ValueError(f"Trace differs from audit in {folder}")
        with np.load(folder / "trace.npz", allow_pickle=False) as trace:
            records.append(describe(row, trace))
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=records[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    destination = args.report / "diagnostics.csv"
    blob = output.getvalue().encode()
    if destination.exists() and destination.read_bytes() != blob:
        raise ValueError(f"Refusing to replace {destination}")
    if not destination.exists():
        destination.write_bytes(blob)
    print(destination, digest(destination))


if __name__ == "__main__":
    main()
