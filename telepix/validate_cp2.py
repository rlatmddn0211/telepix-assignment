"""Run the ten CP2 development placements without retries or replacement."""

import argparse
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from .expert import GRIP, run_episode
from .task import PLACEMENTS, make_model


def _json(values):
    """Keep diagnostic reports readable even for a non-finite failed trial."""
    def clean(v):
        if isinstance(v, dict):
            return {key: clean(value) for key, value in v.items()}
        if isinstance(v, list):
            return [clean(value) for value in v]
        return None if isinstance(v, float) and not math.isfinite(v) else v

    return json.dumps(clean(values), indent=2, allow_nan=False) + "\n"


def save_trial(folder, label, episode):
    """Write the outcome and the exact time-aligned state / command timeline."""
    report = episode.report
    (folder / f"{label}.json").write_text(_json(report))
    frames = episode.frames
    # N commands, N+1 states. Last state is terminal and has no outgoing action.
    states = {key: np.array([getattr(frame, key) for frame in frames])
              for key in vars(frames[0]) if key != "action"}
    actions = np.asarray([frame.action for frame in frames[:-1]]).reshape(-1, 7)
    np.savez_compressed(folder / f"{label}.npz", **states, action=actions)


def evaluate(model, cases, out, *, grip=GRIP, videos=False):
    out.mkdir(parents=True, exist_ok=True)
    cases = list(cases)
    if not cases or len(set(cases)) != len(cases) or not set(cases) <= set(range(1, len(PLACEMENTS) + 1)):
        raise ValueError("Select distinct placement numbers from 1 to 10")
    results = []
    for case in cases:
        xy = PLACEMENTS[case - 1]
        label = f"case_{case:02d}"
        episode = run_episode(model, xy, grip=grip)
        save_trial(out, label, episode)
        r = episode.report
        row = dict(case=case, **{k: r[k] for k in
                   ("xy_mm", "success", "failure", "last_stage", "duration_s", "metrics")})
        results.append(row)
        print(f"{label} {r['xy_mm']} mm: {r['failure'] or 'PASS'} "
              f"at {r['last_stage']} ({r['duration_s']:.3f}s)", flush=True)
        if videos:
            from .cp2_video import record
            record(model, episode, out / f"{label}.mp4", full=(case == 1 or not r["success"]))
    successes = sum(r["success"] for r in results)
    summary = {"mujoco": mj.__version__, "step_s": model.opt.timestep,
               "closure": grip, "attempts": len(results), "successes": successes,
               "rate": successes / len(results), "cases": results}
    (out / "summary.json").write_text(_json(summary))
    print(f"{successes}/{len(results)} successful. Report: {out / 'summary.json'}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Output directory")
    parser.add_argument("--case", type=int, choices=range(1, len(PLACEMENTS) + 1),
                        help="One development placement, numbered from 1 (center)")
    parser.add_argument("--videos", action="store_true", help="Record each attempted placement")
    parser.add_argument("--open-gripper", action="store_true",
                        help="Negative control, expect failure at grasp with jaws open")
    args = parser.parse_args()
    if args.open_gripper and args.case not in (1, None):
        parser.error("The open-gripper control is defined on case 1")
    cases = [args.case] if args.case else range(1, len(PLACEMENTS) + 1)
    name = f"cp2_case_{args.case:02d}" if args.case else "cp2"
    if args.open_gripper:
        cases, name = [1], "cp2_open"
    summary = evaluate(make_model(), cases, args.out or Path("outputs") / name,
                       grip=0 if args.open_gripper else GRIP, videos=args.videos)
    if args.open_gripper:
        if summary["cases"][0]["failure"] != "grasp_failed":
            raise SystemExit("Open jaws did not trigger the expected grasp failure")
    elif summary["successes"] != len(cases):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
