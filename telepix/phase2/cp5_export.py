"""Lossless CP5 handovers, frozen 200K readback, and an approval-only ACT view.

Run with .venv-act. Example:
    python -m telepix.phase2.cp5_export outputs/phase2/cp5/v1 pilot <branch-id> ...
No export by itself authorizes training. The inverse actions must pass physics
replay and the branch must be listed separately in approved.jsonl.
"""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from ..act_smoke import CHUNK, EXECUTE
from ..cp3_dataset import ACTDataset, RGB, STATE, read_json
from ..cp3_raw import CAMS, SHAPE, check, digest, write_json
from .dataset import FPS, TASK, file_hashes, statistics
from .placements import ROOT as EXPERT, load as placements
from .train import batch, load_policy

RUN = Path("outputs/phase2/cp4/act200k")
PARENTS = RUN / "eval/200000/train50/raw"
MODEL = RUN / "train50/epoch_234.pt"
SHA = "5eac977ed968fb1be7f531a9d29acf8d2a0e4de1bebe34ec71cde77829a2a850"
REPO = "local/oresat-cp5"


def _path(root, name):
    check(isinstance(name, str) and name not in ("", ".", "..") and Path(name).name == name
          and not (root / name).is_symlink(), "Invalid id, path or link")
    return root / name


def _trial(folder, success):
    audit = read_json(_path(folder, "audit.json"))
    check(audit["success"] is success and set(audit["files"]) == {
        "trial.json", "trace.npz", "external.npy", "wrist.npy"}, "Wrong trial or missing files")
    for name, sha in audit["files"].items():
        check(digest(_path(folder, name)) == sha, f"Raw SHA256 mismatch {folder}/{name}")
    trial = read_json(folder / "trial.json")
    check(trial["success"] is success and trial["id"] == folder.name and trial["split"] == "train",
          "Foreign, failed or mislabeled trial")
    return trial


def _frames(folder, cam):
    return np.load(folder / f"{cam}.npy", mmap_mode="r", allow_pickle=False)


def _handover(folder, parent, q):
    with np.load(folder / "trace.npz") as child, np.load(parent / "trace.npz") as trace:
        match = np.flatnonzero(trace["query_ms"] == q)
        check(len(match) == 1 and np.array_equal(trace["rgb_ms"], trace["query_ms"])
              and child["ms"][0] == q and child["rgb_ms"][0] == q,
              "Handover was not a recorded ACT query")
        j = int(match[0])
        k = int(np.searchsorted(trace["ms"], q))
        check(trace["ms"][k] == q and all(np.array_equal(trace[key][k], child[key][0])
              for key in ("signature", "state", "prev_target", "velocity", "qpos", "qvel")),
              "First observation or dynamics changed")
        check(not child["limited"].any()
              and np.array_equal(child["request"], child["action"]),
              "Clipped correction")
        n = len(child["action"])
    delta = {c: int(np.abs(_frames(folder, c)[0].astype("i2") - _frames(parent, c)[j]).max())
             for c in CAMS}
    # Match the CP3 rerender tolerance. Encoded images must still be bit-exact.
    check(max(delta.values()) <= 1, "Missing or shifted handover image")
    return n, delta


def selection(root, ids, info):
    """Bind each episode to a failed training rollout at the same physical state."""
    check(ids and len(ids) == len(set(ids)), "Empty or repeated branch")
    check(digest(EXPERT / "splits/train.json") == info["split_sha256"], "Training split changed")
    bank = {x["placement_id"]: x["xy_um"] for x in placements(EXPERT)}
    source = read_json(_path(root, "source.json"))
    check(source["checkpoint"] == SHA and source["stats"] == info["stats"], "Wrong source model")
    rows = []
    offset = 0
    for name in ids:
        folder = _path(root / "branches", name)
        r = _trial(folder, True)
        p, q = r["placement_id"], r["branch_ms"]
        check(p in bank and r["xy_um"] == bank[p] and r["parent_id"] == "act_" + p
              and r["kind"] == "cp5" and r["branch_kind"] in ("A", "B", "C")
              and r["warmup_steps"] == 0 and isinstance(q, int)
              and q < r["elapsed_ms"] <= 18000 and r["strict_ms"] >= 1000
              and r["max_verify_error_mm"] <= .05, "Invalid correction, source or split")
        parent = _path(PARENTS, r["parent_id"])
        original = source["placements"][p]
        check(original["parent_id"] == r["parent_id"] and original["xy_um"] == bank[p]
              and original["parent_sha256"] == r["parent_sha256"] == digest(parent / "audit.json"),
              "Wrong parent SHA256")
        failed = _trial(parent, False)
        check(failed["kind"] == "policy" and failed["policy"]["checkpoint"] == SHA
              and failed["policy"]["stats"] == info["stats"] and q < failed["elapsed_ms"]
              and all(failed[k] == r[k] for k in ("xy_um", "placement_id", "mujoco", "case",
                       "rail_mm", "files_version", "limit_ms", "physics_hz", "fps")),
              "Foreign policy, normalization or physics")
        n, delta = _handover(folder, parent, q)
        check(type(r["correction_steps"]) is int and 0 < r["correction_steps"] <= n,
              "Empty or invalid correction interval")
        fields = {key: r[key] for key in ("id", "placement_id", "parent_id", "kind", "split",
                                          "branch_kind", "branch_ms", "correction_steps", "intervention_role")}
        rows.append(dict(fields, raw_start=0, start=offset, length=n, episode_index=len(rows),
                         source=digest(folder / "audit.json"), parent_sha256=digest(parent / "audit.json"),
                         rgb_max_delta=delta))
        offset += n
    return rows


def _arrays(root, row):
    folder = root / "branches" / row["id"]
    n = row["length"]
    with np.load(folder / "trace.npz") as trace:
        state, action, ms = trace["state"], trace["action"], trace["ms"]
        check(np.array_equal(trace["time"], ms / 1000.)
              and np.array_equal(trace["rgb_ms"], ms[:-1])
              and np.array_equal(ms[:-1], row["branch_ms"] + 50*np.arange(n))
              and np.array_equal(np.diff(ms), trace["executed_ms"])
              and 0 < ms[-1]-ms[-2] <= 50, "Unexpected RGB or action time")
    check(state.shape == (n+1, 7) and action.shape == (n, 7)
          and state.dtype == action.dtype == np.float64
          and np.isfinite(state).all() and np.isfinite(action).all()
          and np.all((state[:, 6] >= -.001) & (state[:, 6] <= .09))
          and np.all((action[:, 6] >= 0) & (action[:, 6] <= 1)), "Invalid state or action")
    rgb = {key: _frames(folder, c) for key, c in zip(RGB, CAMS, strict=True)}
    check(all(x.shape == (n, *SHAPE) and x.dtype == np.uint8 for x in rgb.values()), "Invalid RGB")
    return state[:-1].astype("f4"), action, rgb


def _write(root, path, rows, info):
    names = [f"J{i+1}_rad" for i in range(6)]
    features = {key: dict(dtype="image", shape=SHAPE, names=["height", "width", "channels"]) for key in RGB}
    features[STATE] = dict(dtype="float32", shape=(7,), names=names+["gap_m"])
    features["action"] = dict(dtype="float32", shape=(7,), names=names+["closure"])
    writer = LeRobotDataset.create(repo_id=REPO, root=path, fps=FPS, features=features,
                                   robot_type="a0912_2f85", use_videos=False,
                                   image_writer_threads=4, video_backend="pyav")
    samples = {STATE: [], "action": []}
    try:
        for row in rows:
            states, actions, images = _arrays(root, row)
            actions = actions.astype("f4")
            for i, action in enumerate(actions):
                rgb = {k: values[i] for k, values in images.items()}
                writer.add_frame({**rgb, STATE: states[i], "action": action, "task": TASK})
            writer.save_episode()
            samples[STATE].append(states)
            samples["action"].append(actions)
            print("Exported", row["id"], len(actions), flush=True)
    finally:
        writer.finalize()
    write_json(path / "cp3.json", dict(repo_id=REPO, episodes=rows, rows=sum(r["length"] for r in rows),
               stats=info["stats"], diagnostic_stats=statistics(samples), floor=info["floor"],
               chunk=CHUNK, fps=FPS, task=TASK, subset="cp5", training_eligible=False,
               checkpoint_sha256=SHA, split_sha256=info["split_sha256"]))


def _readback(root, path, rows, info):
    """Check every LeRobot observation and every element of every 20-action window."""
    data = ACTDataset(path)
    check(data.info["episodes"] == rows and data.info["stats"] == info["stats"]
          and data.info["floor"] == info["floor"] and data.base.fps == FPS
          and len(data) == data.info["rows"] and data.base.meta.info.codebase_version == "v3.0",
          "Wrong LeRobot metadata")
    output = path / "readback"
    output.mkdir()
    hashes = {}
    max_error = 0.
    for row in rows:
        states, original, images = _arrays(root, row)
        n = len(original)
        actions = torch.from_numpy(original.astype("f4"))
        direct = torch.empty_like(actions)
        for i in range(n):
            x = data.base[row["start"]+i]
            check(int(x["episode_index"]) == row["episode_index"] and int(x["frame_index"]) == i
                  and int(x["index"]) == row["start"]+i and abs(float(x["timestamp"])-i/FPS) < 1e-6
                  and np.array_equal(x[STATE].numpy(), states[i]), "Episode, time or state mismatch")
            indices = torch.arange(CHUNK) + i
            check(torch.equal(x["action_is_pad"], indices >= n)
                  and torch.equal(x["action"], actions[indices.clamp(max=n-1)]),
                  f"Mask or target mismatch in {row['id']} at {i}")
            direct[i] = x["action"][0]
            for key, rgb in images.items():
                check(np.array_equal(x[key].permute(1, 2, 0).numpy(), rgb[i].astype("f4")/255),
                      f"RGB mismatch in {row['id']} at {i}/{key}")
        normalized = (direct - data.means["action"]) / data.scales["action"]
        recovered = data.denormalize_action(normalized).numpy()
        error = float(np.abs(recovered - original).max())
        check(error <= 5e-7 and recovered.dtype == np.float32, "Frozen inverse action error")
        max_error = max(max_error, error)
        filename = row["id"] + ".npy"
        np.save(output / filename, recovered)
        hashes[filename] = digest(output / filename)
        print("Verified", row["id"], n, flush=True)
    return data, dict(episodes=len(rows), rows=len(data), images_checked=2*len(data),
                      masks_checked=len(data), actions_checked=len(data), readback_sha256=hashes,
                      max_inverse_error=max_error)


@torch.inference_mode()
def _smoke(data, policy, device):
    """Frozen validation loss and inference. Include a handover and a padded window."""
    ids = sorted({0, data.lengths[0]-1, data.info["episodes"][-1]["start"], len(data)-1})
    inputs = batch(data, torch.tensor(ids), device)
    check(inputs["action"].shape == (len(ids), CHUNK, 7) and inputs[STATE].shape == (len(ids), 7)
          and all(x.isfinite().all() for x in inputs.values()), "Invalid ACT batch")
    policy.requires_grad_(False)
    policy.eval()
    loss, terms = policy(inputs)
    obs = {key: inputs[key] for key in (*RGB, STATE)}
    prediction = policy.predict_action_chunk(obs)
    check(torch.isfinite(loss) and prediction.shape == inputs["action"].shape
          and torch.isfinite(data.denormalize_action(prediction)).all(), "ACT probe failed")
    # The default VAE ACT eval forward uses the same prior as inference and masked L1.
    expected = (prediction - inputs["action"]).abs()[~inputs["action_is_pad"]].mean()
    torch.testing.assert_close(loss, expected)
    policy.reset()
    queue = torch.stack([policy.select_action(obs) for _ in range(EXECUTE)], dim=1)
    torch.testing.assert_close(queue, prediction[:, :EXECUTE])
    policy.reset()
    return dict(passed=True, device=device, indices=ids, chunk_shape=list(prediction.shape),
                loss=loss.item(), terms=terms, inference_keys=list(obs), optimizer_steps=0,
                first_prediction=data.denormalize_action(queue[0, 0]).tolist(),
                first_target=data.denormalize_action(inputs["action"][0, 0]).tolist())


def _verify_files(path):
    report = read_json(_path(path, "verification.json"))
    files = file_hashes(path)
    files.pop("verification.json")
    check(report["passed"] is True and report["optimizer_steps"] == 0 and report["smoke"]["passed"]
          and report["checkpoint_sha256"] == SHA and report["files"] == files,
          "Invalid verification or changed exported files")
    return report


def export(root, dest, ids, device):
    path = _path(root, dest)
    check(digest(MODEL) == SHA, "Wrong checkpoint SHA256")
    policy, info = load_policy(MODEL, device)
    rows = selection(root, ids, info)
    if path.exists():
        report = _verify_files(path)
        check(report["source_sha256"] == digest(root / "source.json")
              and read_json(path / "cp3.json")["episodes"] == rows, "Changed source or selection")
        return report
    with TemporaryDirectory(dir=root, prefix=".cp5-") as tmp:
        work = Path(tmp) / dest
        _write(root, work, rows, info)
        data, checks = _readback(root, work, rows, info)
        smoke = _smoke(data, policy, device)
        report = dict(checks, passed=True, files=file_hashes(work), smoke=smoke,
                      optimizer_steps=0, checkpoint_sha256=SHA, lerobot=version("lerobot"),
                      source_sha256=digest(root / "source.json"))
        write_json(work / "verification.json", report)
        work.rename(path)
        return report


class _Approved(torch.utils.data.Dataset):
    """Keep the original future commands and padding but restrict eligible start indices."""

    def __init__(self, data, rows):
        self._data = data
        self.means, self.scales = data.means, data.scales
        self._indices = []
        items = []
        for row in rows:
            start, count = row["start"], row["correction_steps"]
            items.append(dict(row, start=len(self._indices), length=count, episode_length=row["length"],
                              episode_index=len(items)))
            self._indices.extend(range(start, start+count))
        self.info = dict(data.info, episodes=items, rows=len(self._indices))
        self.lengths = [r["length"] for r in items]

    def __len__(self):
        return len(self._indices)

    def __getitem__(self, i):
        return self._data[self._indices[i]]

    def denormalize_action(self, x):
        return self._data.denormalize_action(x)


def approved_dataset(root, dest="lerobot"):
    """Load only replay-approved unique parents from the frozen export, in manifest order."""
    root = Path(root)
    approvals = [json.loads(s) for s in _path(root, "approved.jsonl").read_text().splitlines() if s.strip()]
    check(approvals, "No approved CP5 branches")
    path = _path(root, dest)
    report = _verify_files(path)
    check(report["source_sha256"] == digest(root / "source.json")
          and digest(MODEL) == SHA, "Changed CP5 source or checkpoint")
    verification = digest(path / "verification.json")
    info = read_json(path / "cp3.json")
    exported = {r["id"]: r for r in info["episodes"]}
    ids = [a["id"] for a in approvals]
    check(set(ids) <= exported.keys(), "Unexported branch")
    # Revalidate original failure and exact handover evidence before exposing any row.
    rows = selection(root, ids, info)
    check(len({r["parent_id"] for r in rows}) == len(rows), "Repeated parent")
    replay = read_json(_path(root, dest + "_replay.json"))
    replays = {r["id"]: r for r in replay["episodes"]}
    check(len(replays) == len(replay["episodes"]) and replay["verification_sha256"] == verification,
          "Mismatched replay report")
    obs = _path(root / "diagnostics/observe", "results.json")
    diagnostic = read_json(obs)
    check(diagnostic["checkpoint_sha256"] == SHA and diagnostic["optimizer_steps"] == 0
          and diagnostic["physical_sha256"] == digest(_path(root, "physical.jsonl")),
          "Changed physical evidence or observation model")
    observations = diagnostic["branches"]
    obs_sha = digest(obs)
    selected = []
    for approval, row in zip(approvals, rows, strict=True):
        name = row["id"]
        item = exported[name]
        result = replays[name]
        decision = observations[name]
        check(approval["observe_sha256"] == obs_sha and decision["passed"] is True
              and decision["role"] == row["intervention_role"] == "recovery"
              and decision["placement_id"] == row["placement_id"] and decision["branch_ms"] == row["branch_ms"],
              "Observation gate failed or preventive only")
        check(item == dict(row, start=item["start"], episode_index=item["episode_index"])
              and result["replay_passed"] is True and result["success"] is True
              and result["limited_before"] == result["limited_after"]
              and result["strict_ms"] >= 1000 and result["max_verify_error_mm"] <= .05
              and result["native_sha256"] == row["source"] and result["parent_id"] == row["parent_id"]
              and approval["verification_sha256"] == verification and approval["replay_passed"] is True
              and result["readback_sha256"] == approval["readback_sha256"]
              == report["readback_sha256"][name + ".npy"]
              == digest(path / "readback" / (name + ".npy")), "Changed branch or missing physical replay")
        selected.append(item)
    return _Approved(ACTDataset(path), selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest")
    parser.add_argument("ids", nargs="+")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    report = export(args.root, args.dest, args.ids, args.device)
    print(f"CP5 verified {report['episodes']} episodes, {report['rows']} rows, 0 updates")


if __name__ == "__main__":
    main()

