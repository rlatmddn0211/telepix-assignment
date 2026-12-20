"""Y-only counterfactuals at the *actual* CP4 observation, diagnostic simulation.

Change initial board Y only, reapply original requests until q, require equal
observable float32 proprioception, previous goals and velocity. Query once and
measure at most four actions. Never use these poses as training examples.
"""
from copy import copy
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import mujoco as mj
import numpy as np

from telepix.cp3_raw import check, digest, write_json, CAMS
from telepix.phase2.cp5_sources import ROOT, PARENTS, JOB, CHECKPOINT
from telepix.phase2.cp5_confirm import fit, infer
from telepix.phase2.cp5_observe import LABELS, signed
from telepix.phase2.placements import read
from telepix.phase2.recorder import create, load
from telepix.phase2.runner import images
from tools.cp5_y_geometry import OUT, Wrist, ORIGINAL_SHA, DECISIONS

RANGES = (1, 4)
POLICY = JOB/"train50/epoch_234.pt"


def fold_model(fold):
    report = read(DECISIONS)
    bank = read(DECISIONS.with_name("bank.json"))
    idx = {tuple(k):i for i,k in enumerate(bank["keys"])}
    items = report["decisions"]["A_y"]["rgb_state"]["predictions"]
    subset = [r for r in items if r["fold"] != fold]
    i = [idx[x["placement_id"],x["source"],x["ms"]] for x in subset]
    with np.load(DECISIONS.with_name("features.npz")) as f:
        inputs = [f[name][i] for name in ("state",*CAMS)]
    return fit(inputs,[x["placement_id"] for x in subset],
               [LABELS["A_y"].index(x["label"]) for x in subset],3)


def classify(runner, predictor, frames):
    import torch
    # Reuse exactly the CP4 preprocessing and cached state for the single query.
    with torch.inference_mode():
        data = runner._observation(frames)
        features = [runner.states[-1].cpu().numpy()[None,:]]
        for camera in CAMS:
            im = data["observation.images."+camera]
            out = runner.policy.model.backbone(im)["feature_map"]
            features.append(out.flatten(1).cpu().numpy())
    return LABELS["A_y"][int(infer(predictor,features)[0])]


def variant(meta, trace, stamp, desired, runner, predictor, wrist):
    from telepix.phase2.bench import SOURCE
    i = stamp//50
    y0 = 1000*trace["tcp_m"][i,1]
    offset = y0 - SOURCE[1] + desired
    check(abs(offset)<=10, "Outside Stage 1")
    trial = dict(meta,xy_um=[meta["xy_um"][0],round(offset*1000)],split="dev",
                 id="synthetic",placement_id="synthetic")
    sim = create(trial,log=False)
    for req in trace["request"][:i]:
        if sim.done:
            return dict(skip="premature stop")
        sim.advance(req)
    if sim.done or "touch" in sim.judge.events_ms:
        return dict(skip="contact or termination")
    if not np.array_equal(sim.observe().astype("f4"),trace["state"][i].astype("f4")):
        return dict(skip="different measured state")
    check(sim.ms==stamp and np.array_equal(sim.limiter.velocity,trace["velocity"][i])
          and np.array_equal(sim.limiter.applied,trace["prev_target"][i]),"History changed")
    pos = sim.judge.telemetry()
    check(abs(pos[13]-pos[10]-desired)<.001 and pos[15]>0,"Placement or support changed")
    with mj.Renderer(sim.model,240,320) as renderer:
        rgb=images(renderer,sim.data)
    runner.reset()
    runner.step(sim.observe(),rgb)
    label=classify(runner,predictor,rgb)
    estimate=float(np.mean(wrist.infer(rgb["wrist"],sim.observe()[:6].astype("f4"))))
    scratch=copy(sim.data)
    def setpoint(command):
        scratch.qpos[:6]=command[:6]
        mj.mj_fwdPosition(sim.model,scratch)
        return float(1000*scratch.site("tcp").xpos[1]-pos[10])
    raw=setpoint(runner.last_chunk[3])
    before=sim.limiter.limited
    for command in runner.last_chunk[:4]:
        if sim.done:
            break
        sim.advance(command)
    last=sim.judge.telemetry()
    full=sim.ms==stamp+200
    return dict(needed_y_mm=float(pos[13]-pos[10]), gap_mm=float(pos[1]), probe=label,
                estimated_y_mm=estimate, geometric=signed(estimate),requested_mm=raw,
                observed_ms=sim.ms-stamp,limited=sim.limiter.limited-before,
                applied_mm=setpoint(sim.limiter.applied) if full else None,
                measured_mm=float(last[10]-pos[10]) if full else None,
                failure=sim.judge.failure)


def batch(rows):
    import torch
    from telepix.cp4_policy import ACTRunner
    from telepix.phase2.train import load_policy
    torch.set_num_threads(1)
    policy,info=load_policy(POLICY,"cuda")
    runner=ACTRunner(policy.requires_grad_(False),info,4)
    wrist=Wrist()
    models={}
    trials=[]
    for row in rows:
        pid=row["placement_id"]
        meta,t=load(PARENTS/"raw"/("act_"+pid))
        fold=row["fold"]
        if fold not in models:
            models[fold]=fold_model(fold)
        # Verify the classifier against this held-out original before changing Y.
        q=row["ms"]
        i,=np.flatnonzero(t["query_ms"]==q)
        frame={k:np.load(PARENTS/"raw"/meta["id"]/(k+".npy"),mmap_mode="r")[i].copy() for k in CAMS}
        runner.reset()
        runner.step(t["state"][q//50],frame)
        check(np.array_equal(runner.last_chunk,t["chunk"][i]),"Original ACT chunk not reproduced")
        check(classify(runner,models[fold],frame)==row["predicted"],"Changed probe")
        for radius in RANGES:
            initial_y=meta["xy_um"][1]*.001
            dy=t["telemetry"][q-1,13]-t["telemetry"][q-1,10]
            info=dict(placement_id=pid,ms=q,radius=radius,fold=fold,
                      original_probe_error=row["label"]!=row["predicted"])
            if abs(initial_y-dy)+radius>10:
                trials.append(dict(info,skip="outside +/-10 mm"))
                continue
            ends={name:variant(meta,t,q,delta,runner,models[fold],wrist)
                  for name,delta in (("minus",-radius),("plus",radius))}
            reason=next((r["skip"] for r in ends.values() if "skip" in r),None)
            trials.append(dict(info,skip=reason,**ends))
        print(pid,flush=True)
    return trials

def summarize(rows):
    result={}
    for radius in RANGES:
        for tag in ("all","six_misses"):
            part=[r for r in rows if r["radius"]==radius and
                  (tag=="all" or r["original_probe_error"])]
            live=[r for r in part if not r["skip"]]
            subgroup=dict(n=len(part), live=len(live),
                probe_both=sum(r["plus"]["probe"]=="plus" and r["minus"]["probe"]=="minus" for r in live),
                geometry_both=sum(r["plus"]["geometric"]=="plus" and r["minus"]["geometric"]=="minus" for r in live))
            for key in ("requested_mm","applied_mm","measured_mm"):
                usable=[r for r in live if r["plus"][key] is not None and r["minus"][key] is not None]
                values=np.array([[r["minus"][key],r["plus"][key]] for r in usable])
                if len(values):
                    delta=values[:,1]-values[:,0]
                    subgroup[key]=dict(n=len(values),increasing=int((delta>0).sum()),
                        straddle=int(((values[:,0]<0)&(values[:,1]>0)).sum()),
                        both_reduce_error=int((np.abs(values-[-radius,radius])<radius).all(axis=1).sum()),
                        median_delta_mm=float(np.median(delta)),median_gain=float(np.median(delta)/(radius*2)))
            result[f"{tag}_{radius}mm"]=subgroup
    return result


def main():
    check(digest(DECISIONS)==ORIGINAL_SHA and digest(POLICY)==CHECKPOINT,"Wrong original")
    inputs=[r for r in read(DECISIONS)["decisions"]["A_y"]["rgb_state"]["predictions"]
            if r["source"]=="policy"]
    with ProcessPoolExecutor(4,mp_context=get_context("spawn")) as pool:
        runs=list(pool.map(batch,[inputs[i::4] for i in range(4)]))
    trials=sorted([r for run in runs for r in run],key=lambda r:(r["placement_id"],r["radius"]))
    check(len(trials)==len(inputs)*len(RANGES)==80,"Incomplete pair audit")
    stats=summarize(trials)
    write_json(OUT/"paired.json",dict(analysis_only=True,code_sha256=digest(Path(__file__)),
               policy_sha256=CHECKPOINT,optimizer_steps=0,summary=stats,rows=trials))
    print(stats)


if __name__=="__main__":
    main()
