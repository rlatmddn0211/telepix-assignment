"""Export and reread verified OreSat demonstrations as isolated LeRobot v3 episodes."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from ..act_smoke import CHUNK, smoke
from ..cp3_dataset import ACTDataset, RGB, STATE, read_json
from ..cp3_raw import CAMS, INIT, SHAPE, check, digest, write_json
from .placements import COUNTS as TRAIN, load as load_placements

DEV = "dev_corrections"
TASK = "Pick up the OreSat solar PCB, align its eight holes with the Y frame, release and retreat."
FPS = 20


def read_index(root, subset):
    check(subset in (*TRAIN, DEV), "Unsupported subset")
    ids = read_json(root / "index" / f"{subset}.json")
    check(isinstance(ids, list) and ids and all(
        isinstance(i, str) and i not in ("", ".", "..") and Path(i).name == i for i in ids
    ) and len(set(ids)) == len(ids), "Invalid or repeated episode ID")
    if subset in TRAIN:
        check(len(ids) == TRAIN[subset], "Unexpected number of expert demonstrations")
        for other in TRAIN:
            if TRAIN[other] < TRAIN[subset]:
                check(set(read_index(root, other)).issubset(ids), "Missing nested training subset")
    return ids


def selection(root, subset):
    ids = read_index(root, subset)
    rows = load_placements(root)
    placements = {row["placement_id"]: row for row in rows}
    check(len(placements) == len(rows) and all(
        name.startswith("train_") and r["split"] == "train" for name, r in placements.items()
    ), "Invalid training split")
    selected = []
    for name in ids:
        folder = root / "raw" / name
        audit = read_json(folder / "audit.json")
        for filename in ("trial.json", "trace.npz", "external.npy", "wrist.npy"):
            file = folder / filename
            check(not file.is_symlink() and digest(file) == audit["files"].get(filename),
                  f"Raw SHA256 mismatch in {name}/{filename}")
        trial = read_json(folder / "trial.json")
        check(audit["success"] is True and trial["id"] == name and trial["success"] is True, f"Invalid demonstration {name}")
        p = trial["placement_id"]
        if subset == DEV:
            check(trial["split"] == "dev" and trial["kind"] == "correction" and p not in placements
                  and trial["warmup_steps"] == 0 and trial["parent_id"]
                  and isinstance(trial["branch_ms"], int) and trial["branch_ms"] >= 0,
                  f"Invalid diagnostic branch {name}")
        else:
            check(p == name and p in placements and trial["xy_um"] == placements[p]["xy_um"]
                  and trial["split"] == "train" and trial["kind"] == "expert"
                  and trial["warmup_steps"] == INIT and trial["parent_id"] is None
                  and trial["branch_ms"] is None, f"Not a training expert on the assigned split: {name}")
        selected.append(dict(id=name, placement_id=p, kind=trial["kind"], split=trial["split"],
                             raw_start=trial["warmup_steps"], parent_id=trial["parent_id"],
                             branch_ms=trial["branch_ms"], source=digest(folder / "audit.json")))
    return selected


def arrays(root, episode):
    """Read observations before the corresponding command, retaining the first recovery frame."""
    folder = root / "raw" / episode["id"]
    k = episode["raw_start"]
    with np.load(folder / "trace.npz", allow_pickle=False) as trace:
        state, action, time = trace["state"], trace["action"], trace["time"]
        check(np.array_equal(trace["rgb_ms"], trace["ms"][:-1])
              and np.array_equal(time, trace["ms"] / 1000.), "RGB timestamps shifted")
    n = len(action)
    check(n > k and action.shape == (n, 7) and action.dtype == np.float64
          and state.shape == (n+1, 7) and time.shape == (n+1,), "Trace dimensions or dtype")
    check(np.isfinite(state).all() and np.isfinite(action).all()
          and np.all((state[:, 6] >= -.001) & (state[:, 6] <= .09))
          and np.all((action[:, 6] >= 0) & (action[:, 6] <= 1)), "State or command outside SI range")
    t0 = (episode["branch_ms"] or 0) / 1000
    check(np.allclose(time, t0+np.arange(n+1)/FPS, rtol=0, atol=1e-8), "Observation/command timing")
    images = {}
    for cam, key in zip(CAMS, RGB, strict=True):
        rgb = np.load(folder / f"{cam}.npy", allow_pickle=False, mmap_mode="r")
        check(rgb.shape == (n, *SHAPE) and rgb.dtype == np.uint8, f"Invalid {cam} frames")
        images[key] = rgb[k:]
    return state[k:-1].astype("f4"), action[k:].astype("f4"), images


def statistics(samples):
    result = {}
    for key, rows in samples.items():
        x = np.concatenate(rows).astype(np.float64)
        result[key] = {"mean": x.mean(axis=0).tolist(), "std": x.std(axis=0).tolist()}
    return result


def export(root, subset):
    selected = selection(root, subset)
    dst = root / subset
    if dst.exists():
        return  # Always audit the existing export again in verify().
    joints = [f"J{i+1}_rad" for i in range(6)]
    features = {key: dict(dtype="image", shape=SHAPE, names=["height", "width", "channels"]) for key in RGB}
    features[STATE] = dict(dtype="float32", shape=(7,), names=joints+["gap_m"])
    features["action"] = dict(dtype="float32", shape=(7,), names=joints+["closure"])
    with TemporaryDirectory(dir=root, prefix=".export-") as tmp:
        path = Path(tmp) / subset
        repo_id = f"local/oresat-{subset}"
        writer = LeRobotDataset.create(repo_id=repo_id, root=path, fps=FPS, features=features,
                                       robot_type="a0912_2f85", use_videos=False,
                                       image_writer_threads=4, video_backend="pyav")
        samples = {STATE: [], "action": []}
        offset = 0
        try:
            for j, row in enumerate(selected):
                states, actions, images = arrays(root, row)
                for i, a in enumerate(actions):
                    frame = {key: rgb[i] for key, rgb in images.items()}
                    writer.add_frame({**frame, STATE: states[i], "action": a, "task": TASK})
                writer.save_episode()
                samples[STATE].append(states)
                samples["action"].append(actions)
                row.update(start=offset, length=len(actions), episode_index=j)
                offset += len(actions)
                if (j+1) % 5 == 0 or j+1 == len(selected):
                    print(f"{subset}: exported {j+1}/{len(selected)}", flush=True)
        finally:
            writer.finalize()
        write_json(path / "cp3.json", dict(repo_id=repo_id, episodes=selected, rows=offset,
                   stats=statistics(samples), floor=1e-6, chunk=CHUNK, fps=FPS, task=TASK,
                   subset=subset, training_eligible=subset in TRAIN,
                   split_sha256=digest(root / "splits/train.json")))
        path.rename(dst)


def file_hashes(path):
    files = {}
    for p in sorted(path.rglob("*")):
        check(not p.is_symlink(), f"Unexpected link: {p}")
        if p.is_file():
            files[str(p.relative_to(path))] = digest(p)
    return files


def check_windows(dataset, row, physical):
    """Check boundary masks, including trajectories shorter than a single chunk."""
    n = len(physical)
    for i in sorted({0, max(0, n-CHUNK), max(0, n-CHUNK+1), n-1}):
        item = dataset[row["start"]+i]
        check(set(item) == {*RGB, STATE, "action", "action_is_pad"}, "Unexpected policy feature")
        j = torch.arange(CHUNK) + i
        check(torch.equal(item["action_is_pad"], j >= n), "Action mask crossed an episode boundary")
        torch.testing.assert_close(dataset.denormalize_action(item["action"]),
                                   physical[j.clamp(max=n-1)], rtol=0, atol=5e-7)


def verify(root, subset):
    path = root / subset
    selected = selection(root, subset)
    info = read_json(path / "cp3.json")
    check(info["task"] == TASK and info["subset"] == subset and info["chunk"] == CHUNK
          and info["fps"] == FPS and info["floor"] == 1e-6 and info["training_eligible"] == (subset in TRAIN)
          and info["split_sha256"] == digest(root / "splits/train.json"), "Wrong task or split")
    dataset = ACTDataset(path)
    direct = LeRobotDataset(info["repo_id"], root=path, video_backend="pyav")
    check(len(direct) == info["rows"] and direct.fps == FPS, "Frame count or control rate changed")
    readback = root / "readback" / subset
    readback.mkdir(parents=True, exist_ok=True)
    offset = 0
    samples = {STATE: [], "action": []}
    hashes = {}
    max_error = 0.
    for j, (row, expected) in enumerate(zip(info["episodes"], selected, strict=True)):
        states, actions, images = arrays(root, expected)
        check(row == dict(expected, start=offset, episode_index=j, length=len(actions)),
              "Episode metadata, raw source or order changed")
        data = np.empty_like(actions)
        for i in range(len(actions)):
            x = direct[offset+i]
            check(int(x["episode_index"]) == j and int(x["frame_index"]) == i
                  and abs(float(x["timestamp"]) - i/FPS) <= 1e-6, "Episode boundary or time mismatch")
            check(np.array_equal(x[STATE].numpy(), states[i]), "State mismatch")
            data[i] = x["action"].numpy()
            for key, rgb in images.items():
                check(np.array_equal(x[key].permute(1, 2, 0).numpy(), rgb[i].astype("f4")/255),
                      f"Image mismatch: {row['id']} frame {i} {key}")
        np.testing.assert_array_equal(data, actions)
        samples[STATE].append(states)
        samples["action"].append(actions)
        physical = torch.from_numpy(data)
        check_windows(dataset, row, physical)
        normalized = (physical - dataset.means["action"]) / dataset.scales["action"]
        recovered = dataset.denormalize_action(normalized).numpy()
        max_error = max(max_error, float(np.abs(recovered - data).max()))
        check(max_error <= 5e-7, "Inverse normalization error")
        filename = row["id"] + ".npy"
        np.save(readback / filename, recovered)
        np.save(readback.parent / filename, recovered)
        hashes[filename] = digest(readback / filename)
        offset += len(actions)
        if (j+1) % 5 == 0 or j+1 == len(selected):
            print(f"{subset}: verified {j+1}/{len(selected)}", flush=True)
    check(offset == len(dataset) == len(direct) and statistics(samples) == info["stats"],
          "Normalization statistics or length changed")
    report = dict(passed=True, subset=subset, episodes=len(selected), rows=offset,
                  training_eligible=subset in TRAIN, images_checked=2*offset, actions_checked=offset,
                  max_inverse_error=max_error, readback_sha256=hashes, files=file_hashes(path))
    write_json(root / "reports" / f"{subset}_readback.json", report)
    return dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("subset", choices=[*TRAIN, DEV])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    export(args.root, args.subset)
    dataset = verify(args.root, args.subset)
    report = smoke(dataset, args.device)
    report["subset"] = args.subset
    report["training_eligible"] = args.subset in TRAIN
    report["readback_sha256"] = digest(args.root / "reports" / f"{args.subset}_readback.json")
    write_json(args.root / "reports" / f"{args.subset}_smoke.json", report)
    print(f"{args.subset}: {len(dataset)} rows, ACT gradients and inference passed, 0 optimizer steps")


if __name__ == "__main__":
    main()
