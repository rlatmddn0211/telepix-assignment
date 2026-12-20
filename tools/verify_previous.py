"""Recheck frozen CP1–CP3 results without collecting placements or training a policy.

Run from the project root with .venv/bin/python -m tools.verify_previous
"""

from concurrent.futures import ProcessPoolExecutor
import json
from datetime import datetime, timezone
import os
from pathlib import Path
import shlex
import shutil
import subprocess
from time import monotonic

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np

from telepix.cp3_raw import check, check_images, digest, replay, verify_files, write_json
from telepix.splits import load_split
from telepix.task import make_model

OUT = Path("outputs/cp4_verify/previous")
FROZEN = Path("outputs/cp3/v1")
REF = Path("results/cp3")
VIEW = OUT / "cp3"
SUMMARY = Path("results/cp4/previous.json")
SIM = ".venv/bin/python"
ACT = ".venv-act/bin/python"
SUBSETS = ("train10", "train100")
_model = None


def read(path):
    return json.loads(path.read_text())


def sources():
    """Require a one-to-one match between used positions, saved trials and published summaries."""
    groups = read(REF / "episodes.json")
    for split, count in (("dev", 50), ("train", 100)):
        records = {rec["placement_id"]: rec for rec in load_split(FROZEN, split)}
        expected = (list(records) if split == "dev" else read(FROZEN / "index/train100.json"))
        rows = groups[split]
        ids = {row["id"] for row in rows}
        check(len(rows) == len(ids) == count and ids == set(expected) <= records.keys(), split)
        for row in rows:
            name = row["id"]
            trial = read(FROZEN / "raw" / name / "trial.json")
            check(trial["xy_m"] == records[name]["xy_m"] and trial["success"] == row["success"]
                  and trial["metrics"] == row["metrics"], f"Wrong trial: {name}")
    check({p.name for p in (FROZEN / "raw").iterdir()} ==
          {r["id"] for rows in groups.values() for r in rows}, "Unregistered raw folder")
    return groups


def replay_case(row):
    global _model
    if _model is None:
        _model = make_model()
    folder = FROZEN / "raw" / row["id"]
    check(digest(folder / "audit.json") == row["audit_sha256"], f"Audit changed: {folder}")
    audit = verify_files(folder)
    run = replay(_model, folder, events=True)
    check(run["success"] and run["events"] == audit["events"]
          and run["events"]["events_ms"] == row["events_ms"], f"Event mismatch: {folder}")
    for key in ("n", "success", "qpos", "qvel", "tip_mm"):
        check(run[key] == audit[key], f"Replay mismatch: {folder}, {key}")
    return dict(id=row["id"], actions=run["n"], qpos=run["qpos"], qvel=run["qvel"],
                files=len(audit["sha256"]), seated_ms=run["events"]["events_ms"]["seated"])


def raw_physics(jobs):
    groups = sources()
    result = {}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for split, rows in groups.items():
            checked = []
            for i, row in enumerate(pool.map(replay_case, rows), 1):
                checked.append(row)
                if i % 10 == 0:
                    print(f"Replayed and verified {split} {i}/{len(rows)}", flush=True)
            write_json(OUT / f"raw_{split}.json", checked)
            result[split] = dict(episodes=len(checked), verified_events=len(checked),
                                 verified_files=sum(r["files"] for r in checked),
                                 actions=sum(r["actions"] for r in checked),
                                 states=sum(r["actions"]+1 for r in checked),
                                 max_qpos_error=max(r["qpos"] for r in checked),
                                 max_qvel_error=max(r["qvel"] for r in checked))
    write_json(OUT / "raw.json", result)


def command(label, *parts):
    args = list(map(str, parts))
    print(shlex.join(args), flush=True)
    env = dict(os.environ, MUJOCO_GL="egl", HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
               HF_HOME=str((OUT / "hf").resolve()))
    OUT.mkdir(parents=True, exist_ok=True)
    start = monotonic()
    with (OUT / f"{label}.log").open("w") as log:
        subprocess.run(args, check=True, env=env, stdout=log, stderr=subprocess.STDOUT)
    return {"command": shlex.join(args), "seconds": round(monotonic()-start, 2)}


def robot():
    commands = [command("cp1", SIM, "-m", "telepix.validate", "--output", OUT / "checks.json")]
    check((OUT / "checks.json").read_bytes() == Path("results/checks.json").read_bytes(), "CP1 changed")
    baseline = read(OUT / "checks.json")
    cp1 = dict(result=baseline["result"], sha256=digest(OUT / "checks.json"),
               identical_to_reference=True, poses=baseline["kinematics"]["poses"],
               max_tcp_drift_mm=baseline["gravity_hold"]["max_tcp_drift_mm"],
               unexpected_contacts=baseline["motion"]["unexpected_contacts"])
    cp2 = {}
    for name, flags in (("cp2", []), ("cp2/open_gripper", ["--open-gripper"])):
        label = name.replace("/", "_")
        dst, ref = OUT / name, Path("results") / name
        commands.append(command(label, SIM, "-m", "telepix.validate_cp2", "--out", dst, *flags))
        commands.append(command(label+"_replay", SIM, "-m", "telepix.replay_cp2", dst, "--rgb"))
        result = read(dst / "summary.json")
        rows = read(dst / "replay.json")
        for filename in ("summary.json", "replay.json"):
            check(read(dst / filename) == read(ref / filename), f"Changed {name}/{filename}")
        for row in rows:
            stem = row["trial"]
            check(read(dst / (stem+".json")) == read(ref / (stem+".json")), f"Changed {stem}")
            with np.load(dst / (stem+".npz")) as run, np.load(ref / (stem+".npz")) as fixed:
                check(set(run.files) == set(fixed.files) and
                      all(np.array_equal(run[k], fixed[k]) for k in fixed.files), f"Changed arrays: {stem}")
        cp2["negative_control" if flags else "expert"] = dict(
            attempts=result["attempts"], successes=result["successes"],
            failures=[r["failure"] for r in result["cases"] if r["failure"]],
            max_duration_s=max(r["duration_s"] for r in result["cases"]),
            states=sum(r["states"] for r in rows), rgb_pairs=sum(r["rgb_pairs"] for r in rows),
            max_qpos_error=max(r["max_abs_qpos_error"] for r in rows),
            max_qvel_error=max(r["max_abs_qvel_error"] for r in rows),
            json_and_npz_match=True)
    write_json(OUT / "robot.json", dict(cp1=cp1, cp2=cp2, commands=commands))


def readback():
    """New caches and readback files. Only frozen train/dev split files are staged."""
    for item in ("splits/manifest.json", "splits/dev.json", "splits/train.json",
                 "index/train10.json", "index/train100.json"):
        path = VIEW / item
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(FROZEN / item, path)
    commands = []
    for name in SUBSETS:
        shutil.copytree(FROZEN / name, VIEW / name, dirs_exist_ok=True)
        commands.append(command(name+"_readback", ACT, "-m", "telepix.cp3_dataset", "verify", VIEW, name))
        expected = REF / f"{name}_readback.json"
        check(read(VIEW / "reports" / expected.name) == read(expected), f"Readback changed: {name}")
        check(read(VIEW / name / "cp3.json") == read(REF / f"{name}_meta.json"), f"Metadata changed: {name}")
    write_json(OUT / "readback.json", commands)


def camera_check():
    import mujoco as mj

    model = make_model()
    results = {}
    with mj.Renderer(model, 240, 320) as renderer:
        for split, rows in sources().items():
            checks = [check_images(model, FROZEN / "raw" / row["id"], renderer) for row in rows]
            results[split] = {"rgb_pairs": sum(c["anchors"] for c in checks),
                              "max_rgb_delta": max(c["max_rgb_delta"] for c in checks)}
            print(split, results[split], flush=True)
    write_json(OUT / "cameras.json", results)


def act_smokes():
    commands = []
    for name in SUBSETS:
        path = VIEW / "reports" / f"{name}_act.json"
        commands.append(command(name+"_act", ACT, "-m", "telepix.act_smoke", VIEW / name, "--out", path))
        actual, reference = read(path), read(REF / path.name)
        for key in ("passed", "episodes", "rows", "seed", "device", "torch", "torchvision", "lerobot",
                    "parameters", "optimizer_steps", "indices", "shapes", "pad_counts", "inference_keys",
                    "nonzero_padded_gradients", "chunk_shape", "actions_after_reset"):
            check(actual[key] == reference[key], f"Changed ACT {name} {key}")
    write_json(OUT / "smoke.json", commands)


def learned_physics(name, jobs):
    command_info = command(name+"_physics", SIM, "-m", "telepix.cp3_physics", VIEW, name, "--jobs", jobs)
    path = VIEW / "reports" / f"{name}_physics.json"
    check(read(path) == read(REF / path.name), f"Float32 replay changed: {name}")
    write_json(OUT / f"{name}_commands.json", command_info)


def summarize():
    robot_report = read(OUT / "robot.json")
    commands = robot_report.pop("commands") + read(OUT / "readback.json") + read(OUT / "smoke.json")
    groups = read(OUT / "raw.json")
    for split, images in read(OUT / "cameras.json").items():
        groups[split].update(render_check=images, audit_hashes_matched=groups[split]["episodes"])
    datasets = {}
    for name in SUBSETS:
        commands.append(read(OUT / f"{name}_commands.json"))
        report_dir = VIEW / "reports"
        data = read(report_dir / f"{name}_readback.json")
        physics = read(report_dir / f"{name}_physics.json")
        act = read(report_dir / f"{name}_act.json")
        datasets[name] = {
            "episodes": data["episodes"], "rows": data["rows"], "images": data["images_checked"],
            "dataset_checksums_matched": len(data["files"]),
            "rows_images_and_metadata_identical": data["passed"],
            "float32_successes": sum(c["success"] for c in physics["cases"].values()),
            "float32_max_tip_error_mm": physics["max_tip_mm"],
            "float32_report_identical": True,
            "act": {k: act[k] for k in ("passed", "device", "torch", "lerobot", "loss",
                                         "parameter_gradient_norm", "nonzero_padded_gradients",
                                         "chunk_shape", "actions_after_reset", "optimizer_steps")},
            "act_structure_matches": True,
            "act_loss_abs_change": abs(act["loss"] - read(REF / f"{name}_act.json")["loss"]),
        }
    train10, train100 = (read(VIEW / "index" / f"{name}.json") for name in SUBSETS)
    check(train10 == train100[:10], "Train10 is not the prefix of train100")
    summary = dict(passed=True, completed_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   rerun=f"{SIM} -m tools.verify_previous", script_sha256=digest(Path(__file__)),
                   input=str(FROZEN), output=str(OUT), commands=commands,
                   internal_checks=["raw_physics(4)", "camera_check()"],
                   **robot_report, cp3={"raw": groups, "datasets": datasets,
                                        "collection_lists_opened": ["dev", "train"],
                                        "new_expert_or_policy_trials": 0, "subset_overlap": len(train10)})
    write_json(SUMMARY, summary)
    print(f"All checks passed. See {SUMMARY}", flush=True)


def main():
    # A separate view keeps the scalar labels and inspection outputs isolated.
    # Raw files are read only. Never call export, collection or split generation.
    VIEW.mkdir(parents=True, exist_ok=True)
    raw_link = VIEW / "raw"
    target = (FROZEN / "raw").resolve()
    if raw_link.is_symlink():
        check(raw_link.resolve() == target, f"Unexpected symlink: {raw_link}")
    else:
        raw_link.symlink_to(target, target_is_directory=True)
    try:
        with ProcessPoolExecutor(max_workers=1) as executor:
            runs = executor.submit(raw_physics, 4)
            robot()
            readback()
            runs.result()
            learned10 = executor.submit(learned_physics, "train10", 4)
            camera_check()
            learned10.result()
            learned100 = executor.submit(learned_physics, "train100", 4)
            act_smokes()
            learned100.result()
        summarize()
    finally:
        raw_link.unlink()


if __name__ == "__main__":
    main()
