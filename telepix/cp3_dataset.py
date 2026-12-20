"""Export, verify and load camera-aligned CP3 LeRobot v3 image datasets."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from .cp3_raw import CAMS, INIT, SHAPE, check, digest, load_trace, targets, verify_files, write_json

STATE = "observation.state"
RGB = [f"observation.images.{cam}" for cam in CAMS]
TASK = "Insert the upright peg into the fixed socket and release it."
HORIZON = 20


def read_json(path):
    return json.loads(path.read_text())


def selection(root, name):
    ids = read_json(root / "index" / f"{name}.json")
    if name == "pilot":
        check(ids == ["case_01"], "Pilot ID")
    else:
        from .splits import load_split, TRAIN10_CELLS
        from collections import Counter
        rows = {r["placement_id"]: r for r in load_split(root, "train")}
        check(len(ids) == len(set(ids)) and set(ids) <= rows.keys(), "Foreign or duplicate ID")
        expected = Counter(TRAIN10_CELLS) if name == "train10" else Counter({i: 4 for i in range(25)})
        check(Counter(rows[i]["cell"] for i in ids) == expected, "Unbalanced selection")
        if name == "train100":
            check(ids[:10] == selection(root, "train10"), "Missing nested subset")
        for i in ids:
            trial = read_json(root / "raw" / i / "trial.json")
            check(trial["xy_m"] == rows[i]["xy_m"], "Wrong placement")
    return ids


def export(root, name):
    ids = selection(root, name)
    dst = root / name
    if dst.exists():
        check([r["id"] for r in read_json(dst / "cp3.json")["episodes"]] == ids, "Selection changed")
        return
    names = [f"J{i+1}_rad" for i in range(6)]
    features = {key: {"dtype": "image", "shape": SHAPE, "names": ["height", "width", "channels"]}
                for key in RGB}
    features[STATE] = {"dtype": "float32", "shape": (7,), "names": names+["gap_m"]}
    features["action"] = {"dtype": "float32", "shape": (7,), "names": names+["closure"]}
    with TemporaryDirectory(prefix=".export-", dir=root) as tmp:
        path = Path(tmp) / name
        repo_id = f"local/telepix-{name}"
        data = LeRobotDataset.create(repo_id=repo_id, root=path, fps=20, features=features,
                                     robot_type="a0912_2f85", use_videos=False,
                                     image_writer_threads=4, video_backend="pyav")
        episodes, arrays = [], {STATE: [], "action": []}
        offset = 0
        try:
            for eid, stem in enumerate(ids):
                folder = root / "raw" / stem
                audit = verify_files(folder)
                r, t = load_trace(folder)
                check(audit["success"] and r["success"] and audit["events"]["success"], "Failed trial")
                state, act = targets(t)
                cameras = [np.load(folder / f"{cam}.npy", mmap_mode="r") for cam in CAMS]
                for i in range(len(act)):
                    frame = {key: img[i+INIT] for img, key in zip(cameras, RGB, strict=True)}
                    data.add_frame({**frame, STATE: state[i], "action": act[i], "task": TASK})
                data.save_episode()
                arrays[STATE].append(state)
                arrays["action"].append(act)
                episodes.append(dict(id=stem, start=offset, length=len(act), raw_start=INIT,
                                     episode_index=eid, source=digest(folder / "audit.json")))
                offset += len(act)
                if (eid+1) % 5 == 0 or eid == 0:
                    print(f"Exported {eid+1}/{len(ids)} episodes", flush=True)
        finally:
            data.finalize()
        stats = {}
        for key, values in arrays.items():
            x = np.concatenate(values).astype(np.float64)
            stats[key] = {"mean": x.mean(0).tolist(), "std": x.std(0).tolist()}
        write_json(path / "cp3.json", dict(repo_id=repo_id, episodes=episodes, rows=offset,
                                          stats=stats, floor=1e-6, chunk=HORIZON, fps=20))
        path.rename(dst)
    print(f"{dst}: {offset} aligned rows", flush=True)


class ACTDataset(torch.utils.data.Dataset):
    """Only RGB, measured state, future targets and padding mask leave this adapter."""

    def __init__(self, path):
        self.path = Path(path)
        self.info = read_json(self.path / "cp3.json")
        self.lengths = [row["length"] for row in self.info["episodes"]]
        self.base = LeRobotDataset(self.info["repo_id"], root=self.path, video_backend="pyav",
                                   delta_timestamps={"action": [i/20 for i in range(HORIZON)]})
        check(len(self.base) == sum(self.lengths), "Loader length")
        self.means, self.scales = {}, {}
        for key, stats in self.info["stats"].items():
            self.means[key] = torch.tensor(stats["mean"], dtype=torch.float32)
            self.scales[key] = torch.tensor(stats["std"], dtype=torch.float32).clamp_min(self.info["floor"])

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x = self.base[i]
        out = {k: x[k] for k in (*RGB, "action_is_pad")}
        for k in (STATE, "action"):
            out[k] = (x[k] - self.means[k]) / self.scales[k]
        return out

    def denormalize_action(self, tensor):
        return tensor * self.scales["action"].to(tensor) + self.means["action"].to(tensor)


def verify(root, name):
    path = root / name
    info = read_json(path / "cp3.json")
    ids = selection(root, name)
    check(ids == [r["id"] for r in info["episodes"]], "Reordered dataset")
    ds = LeRobotDataset(info["repo_id"], root=path, video_backend="pyav")
    check(len(ds) == info["rows"] and ds.fps == 20, "Frame count or rate mismatch")
    folder_out = root / "index" / f"{name}_readback"
    folder_out.mkdir(parents=True, exist_ok=True)
    offset = 0
    for eid, row in enumerate(info["episodes"]):
        stem = row["id"]
        folder = root / "raw" / stem
        check(row["source"] == digest(folder / "audit.json"), "Audit changed")
        verify_files(folder)
        _, t = load_trace(folder)
        state, act = targets(t)
        check(offset == row["start"] and len(act) == row["length"], "Index gap")
        cameras = [np.load(folder / f"{cam}.npy", mmap_mode="r") for cam in CAMS]
        readback = np.empty_like(act)
        for i in range(len(act)):
            x = ds[offset+i]
            check(int(x["episode_index"]) == eid and int(x["frame_index"]) == i
                  and abs(float(x["timestamp"]) - i / 20) <= 1e-6, "Boundary or time mismatch")
            check(np.array_equal(x[STATE].numpy(), state[i]), f"State mismatch {stem}/{i}")
            readback[i] = x["action"].numpy()
            for key, img in zip(RGB, cameras, strict=True):
                y = x[key]
                expected = img[i+INIT].astype(np.float32) / 255
                check(y.dtype == torch.float32 and np.array_equal(y.permute(1, 2, 0).numpy(), expected),
                      f"RGB mismatch {key}/{stem}/{i}")
        np.testing.assert_array_equal(readback, act)
        np.save(folder_out / f"{stem}.npy", readback)
        offset += len(act)
        if eid % 10 == 0:
            print(f"Read {eid+1}/{len(ids)} episodes", flush=True)
    check(offset == len(ds), "Overlapping episodes")
    dataset = ACTDataset(path)
    for row in info["episodes"]:
        n = row["length"]
        actions = torch.from_numpy(np.load(folder_out / (row["id"] + ".npy")))
        for i in (0, n-HORIZON, n-HORIZON+1, n-1):
            x = dataset[row["start"] + i]
            j = torch.arange(HORIZON)+i
            check(torch.equal(x["action_is_pad"], j >= n), "Mask mismatch")
            torch.testing.assert_close(dataset.denormalize_action(x["action"]), actions[j.clamp(max=n-1)],
                                       rtol=0, atol=5e-7)
    hashes = {str(p.relative_to(path)): digest(p) for p in sorted(path.rglob("*")) if p.is_file()}
    write_json(root / "reports" / f"{name}_readback.json",
               dict(rows=offset, images_checked=2*offset, episodes=len(ids), passed=True, files=hashes))
    print(f"PASS {offset} rows, {2*offset} lossless RGB images")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["export", "verify"])
    parser.add_argument("root", type=Path)
    parser.add_argument("name", choices=["pilot", "train10", "train100"])
    args = parser.parse_args()
    (export if args.mode == "export" else verify)(args.root, args.name)
