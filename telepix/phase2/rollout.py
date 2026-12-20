"""Record actual solar ACT rollouts and isolate possible teacher continuations for review."""

import argparse
from collections import Counter
from pathlib import Path

from ..control import PlanError
from ..cp3_raw import check, digest, write_json
from .diagnose import analyze
from .placements import COUNTS, ROOT, freeze, load as bank, read
from .recorder import collect, load, metadata
from .replay import fork, replay


def record_policy(out, row, runner, config, limits, recover=False):
    """Do not allow a teacher, simulator state or task clock into ACT prediction."""
    check(not recover or row["split"] == "train", "Never mine validation rollouts")
    meta = metadata(row, name="act_" + row["placement_id"], kind="policy")
    meta["policy"] = config
    eid = meta["id"]
    result = collect(out, meta, policy=runner)
    replay(out, eid)
    r, trace = load(out / "raw" / eid)
    report = analyze(r, trace, limits)
    report.update(success=result["success"], placement_id=row["placement_id"], branches=[])
    if recover and not result["success"]:
        for index, candidate in enumerate(report["candidates"]):
            if not candidate["deviation_present"]:
                continue
            child = f"{eid}_branch_{index}"
            try:
                outcome = fork(out, eid, child, candidate["ms"], candidate["kind"])
                replay(out, child)
            except PlanError as exc:
                report["branches"].append(dict(id=child, accepted=False, error=exc.code,
                                                detail=str(exc)))
                continue
            eligible = (outcome["success"] and outcome["limiter"]["limited"] == 0
                        and outcome["correction_steps"] > 0)
            report["branches"].append(dict(id=child, accepted=False,
                                           status="needs_observability_and_readback" if eligible
                                           else "rejected", error=outcome["failure"],
                                           correction_steps=outcome["correction_steps"]))
            if eligible:
                break
    write_json(out / "diagnostics" / f"{eid}.json", report)
    return report


def evaluate(root, checkpoint, out, subset, execute, device, recover):
    import torch
    from ..cp4_policy import ACTRunner
    from .train import load_policy
    check(not recover or subset in COUNTS, "Validation data cannot feed new training")
    policy, info = load_policy(checkpoint, device)
    check(info["split_sha256"] == digest(root/"splits/train.json"), "Foreign training set")
    runner = ACTRunner(policy, info, execute)
    torch.set_num_threads(1)
    rows = bank(root, "val") if subset == "val20" else bank(root)[:COUNTS[subset]]
    calib = root / "reports" / "limits.json"
    config = dict(checkpoint=digest(checkpoint), subset=subset, execute=execute, device=device,
                  placements=[r["placement_id"] for r in rows], limits=digest(calib),
                  stats=info["stats"], steps=policy.cp4_run["updates"], recover=recover)
    freeze(out / "config.json", config)
    trials = [record_policy(out, row, runner, config, read(calib), recover) for row in rows]
    write_json(out/"summary.json", dict(attempts=len(trials), successes=sum(int(t["success"]) for t in trials),
                                        reasons=dict(Counter(t["failure"] or "success" for t in trials)),
                                        trials=trials))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--subset", choices=(*COUNTS, "val20"), default="pilot1")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--execute", type=int, choices=(4,1), default=4)
    parser.add_argument("--recover", action="store_true")
    evaluate(**vars(parser.parse_args()))
