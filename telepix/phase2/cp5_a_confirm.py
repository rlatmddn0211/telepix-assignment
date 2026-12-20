"""Reserve-only transfer check. These 19 handovers never enter an A2 fit or dataset."""
import argparse
from concurrent.futures import ProcessPoolExecutor

import mujoco as mj
import numpy as np

from ..control import PlanError
from ..cp3_raw import CAMS, check, digest, write_json
from . import cp5_a_observe as probe, cp5_a_plan as plan, cp5_reserve as reserve
from .cp5_a_collect import ROOT, protocol
from .cp5_branches import records
from .cp5_confirm import fit, infer, reserve_inputs, summary
from .cp5_observe import encode, signed
from .placements import read
from .replay import restore
from .runner import images

DEST = ROOT / "confirmation"


def rollout(pair):
    pid, window = pair
    ms = window["ms"]
    actor = "act_"+pid
    sim = restore(reserve.PARENTS, actor, ms)
    # Save only the two pre-command observations. No teaching targets or anchors.
    samples, pixels = {}, {c: [] for c in CAMS}

    class Preview(plan.StagedExpert):
        def send(self, stage, command):
            if stage in plan.ALIGN_STAGES:
                for key in (("initial", "fine") if stage == "fine" else ("initial",)):
                    if key in samples:
                        continue
                    row = sim.judge.telemetry()
                    check((sim.ms-ms) % 200 == 0, "Not an ACT boundary")
                    samples[key] = dict(ms=sim.ms, xy_mm=(row[12:14]-row[9:11]).tolist(),
                                        state=sim.observe().astype("f4").tolist(), i=len(samples))
                    for cam, image in images(renderer, sim.data).items():
                        pixels[cam].append(image)
            super().send(stage, command)

    report = dict(placement_id=pid, branch_ms=ms, samples=samples,
                  parent_sha256=digest(reserve.PARENTS/"raw"/actor/"audit.json"))
    with mj.Renderer(sim.model, 240, 320) as renderer:
        try:
            report.update(Preview(sim).run())
        except PlanError as exc:
            report.update(success=False, failure=exc.code, elapsed_ms=sim.ms)
    folder = DEST / pid
    folder.mkdir(parents=True, exist_ok=True)
    for cam in CAMS:
        np.save(folder / (cam+".npy"), np.array(pixels[cam]))
    report["frames"] = {cam:digest(folder/(cam+".npy")) for cam in CAMS}
    return report


def prepare():
    _, _, windows, _, _ = reserve_inputs()
    check(len(windows) == 19 and read(ROOT/"protocol.json") == protocol(), "Wrong confirmation source")
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(rollout, sorted(windows.items())))
    write_json(DEST/"inputs.json", dict(rows=rows, source=digest(reserve.ROOT/"source.json"),
               protocol=digest(ROOT/"protocol.json"), code=digest(__file__),
               train=False, optimizer_steps=0))
    print("Reserve physical", sum(r["success"] for r in rows), "/", len(rows))


def compare():
    check(read(ROOT/"protocol.json") == protocol(), "Changed staged code")
    audit = read(DEST/"inputs.json")
    check(audit["source"] == digest(reserve.ROOT/"source.json") and audit["code"] == digest(__file__)
          and audit["protocol"] == digest(ROOT/"protocol.json"), "Stale reserve")
    folds = read(probe.V1 / "diagnostics/observe/results.json")["folds"]
    bank, paths, features, _ = probe.collect(records(ROOT/"physical.jsonl"), folds)
    for row in audit["rows"]:
        pid = row["placement_id"]
        check(pid.startswith("reserve_") and pid not in folds and
              all(digest(DEST/pid/(c+".npy")) == row["frames"][c] for c in CAMS), "Reserve leakage")
        for stage, s in row["samples"].items():
            paths[pid, stage] = DEST/pid
            features[pid, stage, s["ms"]] = s["i"], np.array(s["state"], dtype="f4")
    blocks = encode(paths, features, "cuda")
    index = {k:i for i, k in enumerate(features)}
    result = {}
    for stage in probe.STAGES:
        result[stage] = {}
        test = [(row["placement_id"], row["samples"][stage]) for row in audit["rows"]
                if stage in row["samples"]]
        held = [index[pid, stage, s["ms"]] for pid,s in test]
        for mode in ("unaugmented","augmented"):
            train = [r for r in bank[stage].values()
                     if mode == "augmented" or r["variant"] in probe.CONTROLS]
            fitting = [index[r["placement_id"], r["id"], r["ms"]] for r in train]
            check(not set(held) & set(fitting), "Leakage")
            model = fit([x[fitting] for x in blocks], [r["placement_id"] for r in train],
                        [probe.LABELS.index(r["y"]) for r in train], 3)
            pred = infer(model, [x[held] for x in blocks])
            rows = [dict(placement_id=pid, source="policy", ms=s["ms"], y_mm=s["xy_mm"][1],
                         label=signed(s["xy_mm"][1]), predicted=probe.LABELS[i])
                    for (pid,s), i in zip(test, pred, strict=True)]
            summary_row = summary(rows, probe.LABELS)
            summary_row.update(correct=sum(r["label"] == r["predicted"] for r in rows), predictions=rows)
            result[stage][mode] = summary_row
            print(stage, mode, summary_row["correct"], "/", len(rows), summary_row["parent_only"])
    write_json(DEST/"results.json", dict(input_sha256=digest(DEST/"inputs.json"),
               source_sha256=digest(ROOT/"physical.jsonl"), stages=result,
               physical=sum(r["success"] for r in audit["rows"]), n=len(audit["rows"]),
               optimizer_steps=0, training_eligible=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "compare"))
    args = parser.parse_args()
    (prepare if args.mode == "prepare" else compare)()
