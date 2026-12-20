"""Which changed inputs moved the ACT closure prediction on the final failed query?

Hybrid observations are a sensitivity analysis. Only unmodified rows are real
observations. The change being decomposed compares the FIRST prediction from
each of two consecutive queries, not overlapping forecasts for the same tick.
"""
import csv
from math import factorial
from pathlib import Path

import numpy as np
import torch

from telepix.act_smoke import CAMERAS, STATE
from telepix.cp3_raw import check, digest
from telepix.cp4_policy import ACTRunner
from telepix.phase2.cp5_export import MODEL
from telepix.phase2.cp5_sources import JOB as CP4, CHECKPOINT
from telepix.phase2.cp6_train import load_policy, JOB
from telepix.phase2.train import load_policy as load_parent
from telepix.phase2 import recorder

ROOT = Path("results/phase2/cp6/diagnosis")
GROUPS = ("arm_joints", "measured_gap", "external", "wrist")


def shapley(y, mask):
    out = 0.
    for m in range(16):
        if m & mask:
            continue
        n = m.bit_count()
        out += factorial(n)*factorial(3-n)/24 * (y[m|mask]-y[m])
    return out


@torch.inference_mode()
def replay(row, runner, folder):
    f = folder/row["subset"]/"raw"/("act_"+row["placement_id"])
    check(digest(f/"audit.json") == row["audit_sha256"], "Changed trial")
    r, t = recorder.load(f)
    check(r["failure"] == "slip" and np.array_equal(t["query_ms"], t["rgb_ms"]), "Wrong query")
    q = t["query_ms"][-2:]
    check(q[-1]-q[0] == 200 and q[-1] == int(row["last_query_ms"]), "Clock error")
    st = t["state"][q//50]
    flags = np.arange(16)[:,None] >> np.arange(4) & 1
    states = torch.as_tensor(np.c_[st[flags[:,0],:6], st[flags[:,1],6]], dtype=torch.float32)
    obs = {STATE: ((states-runner.state_mean)/runner.state_scale).to(runner.device)}
    for k, name in enumerate(CAMERAS):
        rgb = np.load(f/(name.rsplit(".",1)[1]+".npy"), mmap_mode="r")[-2:]
        obs[name] = torch.from_numpy(rgb[flags[:,k+2]]).permute(0,3,1,2).contiguous().float().div_(255).to(runner.device)
    y = (runner.policy.predict_action_chunk(obs).cpu()*runner.action_scale+runner.action_mean).double().numpy()[:,0,6]
    err = np.max(abs(y[[0,15]] - t["chunk"][-2:,0,6]))
    check(err < 1e-5, "Batched predictions do not reproduce live observations")
    phi = {name:shapley(y,1<<k) for k,name in enumerate(GROUPS)}
    check(abs(sum(phi.values()) - (y[15]-y[0])) < 1e-9, "Wrong decomposition")
    return dict(arm=row["arm"], subset=row["subset"], placement_id=row["placement_id"],
                first_old=y[0], first_new=y[15], max_replay_error=err, **phi,
                **{f"mask_{i:04b}":v for i,v in enumerate(y)})


if __name__ == "__main__":
    torch.set_num_threads(1)
    rows = list(csv.DictReader((ROOT/"grip_replay.csv").open()))
    result = []
    for arm in ("cp4","base","recovery"):
        if arm == "cp4":
            check(digest(MODEL) == CHECKPOINT, "Invalid reference")
            runner = ACTRunner(*load_parent(MODEL,"cuda"))
            folder = CP4/"eval/200000"
        else:
            runner = ACTRunner(*load_policy(JOB/arm/"step_300000.pt","cuda"))
            folder = JOB/"eval"/arm/"300000"
        result.extend(replay(r, runner, folder) for r in rows if r["arm"] == arm)
    check(len(result) == len(rows) == 32, "Missing slip episodes")
    with (ROOT/"replan.csv").open("w") as f:
        writer = csv.DictWriter(f,fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    for a,s in sorted(set((r["arm"],r["subset"]) for r in result)):
        vals = [r for r in result if r["arm"] == a and r["subset"] == s]
        print(a,s,len(vals),{k:round(float(np.mean([r[k] for r in vals])),6)
                              for k in ("first_old","first_new",*GROUPS)})

