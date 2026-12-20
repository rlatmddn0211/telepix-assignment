"""Local 1 s ACT diagnosis after expert braking and vertical clearance.

Use the control boundary at or immediately before the expert's first center
command on the 200 ms ACT query grid. This is a post-intervention experiment.
No new successful labels, updates or CP6 evaluations are generated.
"""

from concurrent.futures import ProcessPoolExecutor
from copy import copy
import json
from multiprocessing import get_context

import mujoco as mj
import numpy as np

from telepix.cp3_raw import CAMS, check, digest, write_json
from telepix.phase2.cp5_observe import signed
from telepix.phase2.cp5_sources import CHECKPOINT, ROOT, read_candidates, restore_candidate
from telepix.phase2.recorder import load
from telepix.phase2.replay import _prefix
from tools.cp5_y_pairs import POLICY, OUT


def follow(sim, runner, start, t, k):
    """Retain real command history and rerender each later ACT query.

    Count a decrease and report the remaining error separately. Compare both
    against the corresponding uninterrupted expert trajectory at the same time.
    """
    from telepix.phase2.runner import images
    series = []
    with mj.Renderer(sim.model,240,320) as renderer:
        for j in range(1,6):
            if j > 1:
                check(not runner.history, "Stateful policy needs full history")
                check(runner.needs_images, "ACT queue was not exhausted")
                for _ in range(4):
                    if sim.done:
                        break
                    rgb=images(renderer,sim.data) if runner.needs_images else None
                    sim.advance(runner.step(sim.observe(),rgb))
            row=sim.judge.telemetry()
            ts=sim.ms-start
            example=t["telemetry"][k*50+ts-1]
            series.append(dict(ms=ts, tcp_to_pcb_y_mm=float(row[13]-row[10]),
                               tcp_to_pcb_x_mm=float(row[12]-row[9]),
                               h_mm=float(row[11]-row[14]),gap_mm=float(row[1]),
                               teacher_y_mm=float(example[13]-example[10]),
                               teacher_x_mm=float(example[12]-example[9]),
                               teacher_h_mm=float(example[11]-example[14]),
                               failure=sim.judge.failure,
                               touched="touch" in sim.judge.events_ms))
            if sim.done:
                break
    return series


def process(tasks):
    import torch
    from telepix.cp4_policy import ACTRunner
    from telepix.phase2.train import load_policy
    torch.set_num_threads(1)
    policy,info=load_policy(POLICY,"cuda")
    act=ACTRunner(policy.requires_grad_(False),info,4)
    rows=[]
    for src,record in tasks:
        folder=ROOT/"branches"/record["id"]
        check(record["source"]==digest(folder/"audit.json"),"Wrong child")
        meta,t=load(folder)
        center=int(np.flatnonzero(t["phase"]=="center")[0])
        k=center//4*4
        start=int(t["ms"][k])
        check(start in t["query_ms"] and start==int(t["rgb_ms"][k]) and meta["success"]
              and meta["parent_sha256"]==src["parent_sha256"],"Invalid child boundary")
        sim=restore_candidate(src,record["branch_ms"])
        sim.telemetry.clear()
        _prefix(sim,t,k)
        check(not sim.done and "touch" not in sim.judge.events_ms,"Expected open hand")
        at=sim.judge.telemetry()
        needed=at[12:14]-at[9:11]
        frames={cam:np.load(folder/(cam+".npy"),mmap_mode="r")[k].copy() for cam in CAMS}
        act.reset()
        first=act.step(sim.observe(),frames)
        scratch=copy(sim.data)
        scratch.qpos[:6]=act.last_chunk[3,:6]
        mj.mj_fwdPosition(sim.model,scratch)
        goal=scratch.site("tcp").xpos*1000.-at[9:12]
        count=sim.limiter.limited
        for step in range(4):
            if sim.done:
                break
            sim.advance(first if step == 0 else act.step(sim.observe()))
        check(sim.ms-start==200,"Partial grid trial")
        end=sim.judge.telemetry()
        delta=end[9:12]-at[9:12]
        remaining=end[12:14]-end[9:11]
        teacher=1000.*(t["tcp_m"][k+4]-t["tcp_m"][k])
        rows.append(dict(placement_id=src["placement_id"],grid_ms=start,
                         lead_ms=(center-k)*50,required_mm=needed.tolist(),
                         y_class=signed(needed[1]),raw_4th_mm=goal.tolist(),
                         actual_mm=delta.tolist(),teacher_mm=teacher.tolist(),
                         limited=sim.limiter.limited-count,residual_mm=remaining.tolist(),
                         final_gap_mm=float(end[1]),start_gap_mm=float(at[1]),
                         trace=follow(sim,act,start,t,k)))
    return rows


def summarize(group):
    n=len(group)
    active=[r for r in group if r["y_class"]!="nominal"]
    d={}
    for key in ("raw_4th_mm","actual_mm","teacher_mm"):
        moves=np.array([r[key] for r in group])
        needs=np.array([r["required_mm"] for r in group])
        rem=needs-moves[:,:2]
        d[key]=dict(same_sign=sum(r[key][1]*r["required_mm"][1]>0 for r in active),
                    reduced_y_error=int((abs(rem[:,1])<abs(needs[:,1])).sum()),
                    reduced_x_error=int((abs(rem[:,0])<abs(needs[:,0])).sum()),
                    reduced_xy_error=int((np.linalg.norm(rem,axis=1)<np.linalg.norm(needs,axis=1)).sum()),
                    median_z_mm=float(np.median(moves[:,2])))
    return dict(n=n,directional=len(active),**d)


def main():
    check(digest(POLICY)==CHECKPOINT, "Changed policy")
    candidates={r["placement_id"]:r for r in read_candidates()}
    records=[json.loads(l) for l in (ROOT/"physical.jsonl").read_text().splitlines()]
    tasks=[(candidates[r["placement_id"]],r) for r in records if r["kind"]=="A"]
    with ProcessPoolExecutor(4,mp_context=get_context("spawn")) as pool:
        runs=list(pool.map(process,[tasks[i::4] for i in range(4)]))
    rows=sorted([r for run in runs for r in run],key=lambda r:r["placement_id"])
    check(len(rows)==len({r["placement_id"] for r in rows})==40,"Wrong locations")
    result={k:summarize([r for r in rows if k=="all" or k==r["y_class"]])
            for k in ("all","plus","minus")}
    write_json(OUT/"resume.json",dict(analysis_only=True,optimizer_steps=0,checkpoint=CHECKPOINT,
               source_sha256=digest(ROOT/"physical.jsonl"),code_sha256=digest(__file__),
               summary=result,rows=rows))
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
