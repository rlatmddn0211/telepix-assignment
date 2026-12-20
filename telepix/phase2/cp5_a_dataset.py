"""Index staged Recovery A diagnostics without duplicating their 20 Hz RGB.

Run .venv-act/bin/python -m telepix.phase2.cp5_a_dataset. Every target is a
contiguous window in one verified expert branch, including a natural continuation
after grasp. Only its first index determines eligibility. The proposed weights
are for inspection, not training admission. No LeRobot export or optimizer here.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from ..act_smoke import CAMERAS, CHUNK, EXECUTE, STATE
from ..cp3_raw import check, digest, write_json
from .cp5_a_collect import protocol
from .cp5_a_observe import boundary, check_triplet, group_variants, observation, validate
from .cp5_branches import jsonlines, records
from .cp5_export import MODEL, _arrays, _path, _smoke
from .cp5_sources import ROOT as V1, CHECKPOINT, PARENTS, NORMALS, TRAIN
from .placements import read
from .train import apply_stats, load_policy

ROOT = V1.parent / "a_v2"
STAGE = {"brake": "A1", "reopen": "A2", "clear": "A2", "coarse": "A3a",
         "fine": "A3b", "descend": "A4", "close": "A4", "grasp": "A4"}
ALIGN = {"coarse", "fine"}


def anchor_rows(row, phases):
    """Start only on actual policy query boundaries. Do not cut targets by phase."""
    n, stop = len(phases), row["correction_steps"]
    check(0 < stop < n and all(p in STAGE for p in phases[:stop])
          and phases[0] == "brake" and all(p in phases[:stop] for p in ("clear", "fine", "descend")),
          "Bad correction boundary")
    start = next(i for i, p in enumerate(phases) if p in ALIGN)
    check(start % EXECUTE == 0 and phases.index("fine") % EXECUTE == 0
          and phases.index("descend") % EXECUTE == 0, "Unaligned phase transition")
    ranks = {phase: i for i, phase in enumerate(STAGE)}
    check(phases[:stop] == sorted(phases[:stop], key=ranks.get), "Reversed correction phase")
    for i in range(0, stop, EXECUTE):
        phase = phases[i]
        if row["variant"] != "original" and phase not in ALIGN:
            continue
        valid, count = min(CHUNK, n-i), min(CHUNK, stop-i)
        yield dict(id=row["id"], placement_id=row["placement_id"], fold=row["fold"],
                   variant=row["variant"], radius_mm=row["radius_mm"], stage=STAGE[phase],
                   phase=phase, index=i, ms=row["branch_ms"]+50*i, valid=valid,
                   correction_tokens=count, action_is_pad=[j >= valid for j in range(CHUNK)],
                   correction_mask=[j < count for j in range(CHUNK)])


def balance(anchors):
    """Equal stage mass; do not let large families, radii or long segments dominate."""
    children = defaultdict(set)
    paths = []
    for a in anchors:
        tags = (a["stage"], a["placement_id"], a["variant"] == "original",
                a["variant"], a["radius_mm"], a["index"])
        paths.append(tags)
        for i, tag in enumerate(tags):
            children[tags[:i]].add(tag)
    for a, tags in zip(anchors, paths, strict=True):
        a["weight"] = 1. / int(np.prod([len(children[tags[:i]]) for i in range(len(tags))]))
    check(abs(sum(a["weight"] for a in anchors)-1.) < 1e-10, "Empty or duplicate anchor")


def inspect(root, row, base):
    """Bind dev variants to their training family without treating them as failures."""
    pid, name = row["placement_id"], row["id"]
    folder = _path(root / "branches", name)
    is_original = row["variant"] == "original"
    pair = ("train", "recovery") if is_original else ("dev", "synthetic")
    check((row["split"], row["role"]) == pair, "Mislabeled sibling")
    src, inv = base[pid], row["inverse"]
    check(row["success"] and row["native_replay"] and row["training_eligible"] is False
          and row["limited_before"] == row["limited_after"] and row["inverse_error"] <= 5e-7
          and inv["success"] and inv["strict_ms"] >= 1000 and inv["max_verify_error_mm"] <= .05
          and inv["elapsed_ms"] == row["elapsed_ms"], "Missing strict replay")
    if is_original:
        check(row["handover_signature"] == src["handover_signature"]
              and max(row["first_rgb_max_delta"].values()) <= 1, "Changed handover")
    check(row["parent_sha256"] == digest(PARENTS/"raw"/row["parent_id"]/"audit.json")
          and row["xy_um"][0] == src["xy_um"][0] and abs(row["xy_um"][1]) <= 10000,
          "Changed parent or position")
    audit = _path(folder, "audit.json")
    file_info = read(audit)
    check(row["source"] == digest(audit) and file_info["success"] is True
          and file_info["files"].keys() == {"trial.json", "trace.npz", "external.npy", "wrist.npy"}
          and all(digest(_path(folder, f)) == sha for f, sha in file_info["files"].items()),
          "Raw trajectory changed")
    meta = read(folder/"trial.json")
    fields = ("id", "parent_id", "parent_sha256", "branch_ms", "placement_id", "split",
              "variant", "radius_mm", "fold", "xy_um", "correction_steps")
    check(all(row[k] == meta[k] for k in fields) and meta["training_eligible"] is False
          and meta["checkpoint"] == CHECKPOINT and meta["handover_signature"] == row["handover_signature"]
          and meta["kind"] == "cp5_a_v2" and meta["branch_kind"] == "A"
          and meta["intervention_role"] == row["role"] and meta["warmup_steps"] == 0
          and meta["success"] and meta["strict_ms"] >= 1000 and meta["max_verify_error_mm"] <= .05
          and meta["elapsed_ms"] <= 18000 and meta["fps"] == 20 and meta["physics_hz"] == 1000
          and row["correction_steps"] == (meta["events_ms"]["grasp"] - row["branch_ms"]+49)//50,
          "Wrong metadata or unsuccessful branch")
    with np.load(folder/"trace.npz") as t:
        phases = t["phase"].tolist()
        check(not t["limited"].any() and np.array_equal(t["request"], t["action"])
              and np.all(t["executed_ms"] == 50) and t["ms"][-1] == meta["elapsed_ms"]
              and np.array_equal(t["query_ms"], t["ms"][:-1:EXECUTE]), "Clipping or query mismatch")
        start = boundary(t, "initial")
        check(start == row["align_index"] and len(phases) == row["length"]
              and t["signature"][0] == row["handover_signature"], "Wrong alignment or trace")
        sample, (_, state) = observation(t, start, row, "initial")
        item = {k: row[k] for k in (*fields, "source", "readback_sha256")}
        item.update(length=len(phases), alignment=start)
        return item, phases, sample, (state, t["velocity"][start], t["prev_target"][start])


class DiagnosticACT(torch.utils.data.Dataset):
    """Direct memory-mapped RGB view. Cache only one episode per worker."""
    def __init__(self, root, path):
        self.root = root
        self.info = read(path / "manifest.json")
        if (path/"verification.json").exists():
            check(digest(path/"manifest.json") == read(path/"verification.json")["manifest_sha256"],
                  "Changed published diagnostic manifest")
        check(self.info["training_eligible"] is False
              and self.info["checkpoint_sha256"] == CHECKPOINT
              and self.info["physical_sha256"] == digest(root/"physical.jsonl")
              and self.info["anchors_sha256"] == digest(path/"anchors.jsonl"), "Stale diagnostic")
        self.anchors = records(path / "anchors.jsonl")
        self.episodes = {e["id"]: e for e in self.info["episodes"]}
        self.lengths = [e["count"] for e in self.episodes.values()]
        self.means, self.scales = {}, {}
        apply_stats(self, self.info["stats"])
        self._last = None

    def __len__(self):
        return len(self.anchors)

    def load(self, name):
        if name != self._last:
            row = self.episodes[name]
            states, actions, images = _arrays(self.root, row)
            self._states = (torch.from_numpy(states) - self.means[STATE])/self.scales[STATE]
            self._actions = (torch.from_numpy(actions.astype("f4")) - self.means["action"])/self.scales["action"]
            self._images = images
            self._last = name

    def __getitem__(self, index):
        a = self.anchors[index]
        self.load(a["id"])
        i = a["index"]
        future = torch.arange(CHUNK) + i
        targets = self._actions[future.clamp(max=len(self._actions)-1)]
        return {**{k: torch.from_numpy(v[i].copy()).permute(2, 0, 1).float()/255
                   for k, v in self._images.items()}, STATE: self._states[i].clone(),
                "action": targets, "action_is_pad": future >= len(self._actions)}

    def denormalize_action(self, tensor):
        return tensor*self.scales["action"].to(tensor) + self.means["action"].to(tensor)


def cohort(root):
    """Every designed branch must appear, with the exact successful subset indexed."""
    check(read(root / "protocol.json") == protocol(), "Changed planner or protocol")
    design = records(root / "design.jsonl")
    attempts = records(root / "attempts.jsonl")
    rows = records(root / "physical.jsonl")
    jobs = {j["id"]: j for j in design}
    check(len(jobs) == len(design) == len(attempts)
          and {a["id"] for a in attempts} == jobs.keys()
          and rows == [a for a in attempts if a["success"] and a["replay_passed"]],
          "Attempt or physical cohort changed")
    for row in attempts:
        check(all(row[k] == v for k, v in jobs[row["id"]].items() if k != "reference"),
              "Attempt differs from designed placement")
    return rows


def build_index(root, path, info):
    rows = cohort(root)
    base = {r["placement_id"]: r for r in records(V1 / "physical.jsonl")
            if r["kind"] == "A" and r["role"] == "recovery"}
    folds = read(V1 / "diagnostics/observe/results.json")["folds"]
    check(len(base) == 40 and len({r["id"] for r in rows}) == len(rows), "Invalid or duplicate source")
    for r in rows:
        validate(r, base, folds)
    keep, complete, partial = group_variants(rows)
    episodes, anchors, samples, inputs = [], [], {}, {}
    selected = [r for r in rows if r["id"] in keep]
    # Most time here is spent hashing the uncompressed camera streams.
    with ThreadPoolExecutor(max_workers=4) as pool:
        inspected = list(pool.map(lambda row: inspect(root, row, base), selected))
    for r, result in zip(selected, inspected, strict=True):
        rid = r["id"]
        episode, phases, samples[rid], inputs[rid] = result
        items = list(anchor_rows(r, phases))
        check(items and items[0]["index"] == (0 if r["variant"] == "original"
                                              else episode["alignment"]), "Lost first observation")
        episodes.append(dict(episode, start=len(anchors), count=len(items)))
        anchors.extend(items)
    for family in complete:
        check_triplet(family, samples, inputs)
    balance(anchors)
    jsonlines(path/"anchors.jsonl", anchors)
    write_json(path/"manifest.json", dict(
        schema="cp5_a_v2_diagnostics", training_eligible=False, optimizer_steps=0,
        evidence={f: digest(root / f) for f in ("protocol.json", "design.jsonl", "attempts.jsonl")},
        episodes=episodes, rows=len(anchors), groups=complete, incomplete=partial,
        excluded_ids=sorted(r["id"] for r in rows if r["id"] not in keep),
        stats=info["stats"], floor=info["floor"], checkpoint_sha256=CHECKPOINT,
        fps=20, chunk=CHUNK, stride=EXECUTE, split_sha256=TRAIN,
        anchors_sha256=digest(path / "anchors.jsonl"), physical_sha256=digest(root / "physical.jsonl"),
        balance_order=["stage", "placement_id", "original_or_synthetic", "variant", "radius_mm", "index"],
        eligibility="diagnostic only; original correction queries and complete synthetic alignment queries"))


def verify(data):
    """Independent per-window checks, plus inverse actions for entire physical episodes."""
    max_error, ticks = 0., 0
    stages, weights, views = Counter(), Counter(), Counter()
    stage_tokens = Counter()
    for row in data.episodes.values():
        name, n = row["id"], row["length"]
        states, actions, images = _arrays(data.root, row)
        data.load(name)
        recovered = data.denormalize_action(data._actions).numpy()
        error = float(abs(recovered-actions).max())
        check(error <= 5e-7 and sha256(recovered.tobytes()).hexdigest() == row["readback_sha256"],
              "Frozen ACT inverse differs from physical replay")
        max_error, ticks = max(error, max_error), ticks+n
        for j in range(row["start"], row["start"]+row["count"]):
            a, sample = data.anchors[j], data[j]
            i = a["index"]
            valid, tokens = min(CHUNK, n-i), min(CHUNK, row["correction_steps"]-i)
            check(a["id"] == name and 0 <= i < row["correction_steps"] and i % EXECUTE == 0
                  and (row["variant"] == "original" or a["phase"] in ALIGN)
                  and a["stage"] == STAGE[a["phase"]]
                  and a["ms"] == row["branch_ms"]+50*i
                  and set(sample) == {*CAMERAS, STATE, "action", "action_is_pad"}
                  and a["valid"] == valid and a["correction_tokens"] == tokens
                  and a["correction_mask"] == [True]*tokens + [False]*(CHUNK-tokens)
                  and a["action_is_pad"] == sample["action_is_pad"].tolist()
                  == [False]*valid + [True]*(CHUNK-valid), "Bad anchor, mask or model feature")
            index = np.minimum(i+np.arange(CHUNK), n-1)
            check(np.array_equal(data.denormalize_action(sample["action"]).numpy(), recovered[index]),
                  "Action window crossed boundary")
            state = (torch.from_numpy(states[i])-data.means[STATE])/data.scales[STATE]
            check(torch.equal(sample[STATE], state), "Shifted proprioception")
            for key in CAMERAS:
                check(np.array_equal(sample[key].permute(1, 2, 0).numpy(), images[key][i].astype("f4")/255),
                      "Shifted camera")
            stages[a["stage"]] += 1
            stage_tokens[a["stage"]] += tokens
            weights[a["stage"]] += a["weight"]
            views[a["variant"]] += 1
    check(sum(stages.values()) == len(data) == data.info["rows"], "Missing anchors")
    check(all(abs(mass - 1./len(stages)) < 1e-10 for mass in weights.values()),
          "Unequal proposed stage mass")
    return dict(episodes=len(data.episodes), parents=len({e["placement_id"] for e in data.episodes.values()}),
                groups=len(data.info["groups"]), excluded=len(data.info["excluded_ids"]),
                rows=len(data), stages=stages, stage_mass=weights, variants=views,
                stage_correction_tokens=stage_tokens,
                inverse_actions_checked=ticks, max_inverse_error=max_error,
                masks_checked=len(data), images_checked=2*len(data),
                correction_tokens=sum(a["correction_tokens"] for a in data.anchors),
                valid_tokens=sum(a["valid"] for a in data.anchors))


def package(root, device):
    evidence = read(V1/"quality.json")["evidence"]
    check(all(digest(V1/file) == evidence[file] for file in
              ("source.json", "physical.jsonl", "diagnostics/observe/results.json"))
          and digest(MODEL) == CHECKPOINT, "Stale v1 evidence or policy")
    policy, info = load_policy(MODEL, device)
    check(info["stats"] == read(V1/"source.json")["stats"]
          and info["split_sha256"] == TRAIN == digest(NORMALS/"splits/train.json"),
          "Foreign normalization or split")
    dst = root / "dataset"
    with TemporaryDirectory(dir=root, prefix=".index-") as tmp:
        path = Path(tmp) / "dataset"
        build_index(root, path, info)
        data = DiagnosticACT(root, path)
        checks = verify(data)
        smoke = _smoke(data, policy, device)
        check(data.info["physical_sha256"] == digest(root/"physical.jsonl"), "Cohort changed")
        report = dict(**checks, passed=True, optimizer_steps=0, training_eligible=False,
                      smoke=smoke, checkpoint_sha256=CHECKPOINT, code_sha256=digest(__file__),
                      manifest_sha256=digest(path/"manifest.json"), physical_sha256=data.info["physical_sha256"])
        write_json(path / "verification.json", report)
        if dst.exists():
            check(all(digest(dst/f) == digest(path/f) for f in ("anchors.jsonl", "manifest.json"))
                  and read(dst/"verification.json") == report, "Existing package differs")
        else:
            path.rename(dst)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = package(ROOT, args.device)
    print(report["episodes"], "episodes", report["rows"], "verified queries",
          report["stages"], "0 updates")


if __name__ == "__main__":
    main()
