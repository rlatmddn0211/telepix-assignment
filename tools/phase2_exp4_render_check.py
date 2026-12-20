"""Check pixel repeatability at the first differing query of the 4-none re-run."""
import csv
from collections import Counter
from pathlib import Path
import mujoco as mj
import numpy as np

from telepix.cp3_raw import CAMS, check, write_json
from telepix.phase2 import recorder
from telepix.phase2.placements import read
from telepix.phase2.runner import images

DIR = Path('results/phase2/exp4')
SUB = Path('val20/exec4_none')
FRESH = Path('outputs/phase2/exp4')/SUB/'raw'
OLD = Path('outputs/phase2/cp6/dual100k/eval/base/300000/val20/raw')


def frame(folder, idx):
    return {c: np.load(folder/(c+'.npy'), mmap_mode='r')[idx].copy() for c in CAMS}


def compare(a, b):
    return {c: int(np.count_nonzero(np.any(a[c] != b[c], axis=2))) for c in CAMS}


def maximum(a, b):
    return max(int(np.abs(a[c].astype(int)-b[c]).max()) for c in CAMS)


def one(row):
    pid = row['placement_id']
    before, after = OLD/('act_'+pid), FRESH/('act_'+pid)
    old, t = recorder.load(before)
    fresh, u = recorder.load(after)
    check(old['xy_um'] == fresh['xy_um'] and old['policy']['checkpoint']==fresh['policy']['checkpoint']
          and old['split']==fresh['split']=='val' and old['policy']['execute']==fresh['policy']['execute']==4,
          'Different validation conditions')
    stamp = row['fresh_first_different_query_ms']
    if not stamp:
        return dict(placement_id=pid, first_difference=False)
    m = int(stamp)
    idx = int(np.flatnonzero(t['query_ms']==m)[0])
    j = m // 50
    check(u['query_ms'][idx] == m and np.array_equal(t['signature'][:j+1], u['signature'][:j+1])
          and np.array_equal(t['state'][:j+1], u['state'][:j+1])
          and np.array_equal(t['request'][:j], u['request'][:j])
          and np.array_equal(t['chunk'][:idx], u['chunk'][:idx]), 'Divergence before render')
    sim = recorder.create(old)
    for action in t['request'][:j]:
        sim.advance(action)
    check(sim.ms == m and recorder.signature(sim.data)==t['signature'][j], 'Replay drift')
    a, b = frame(before, idx), frame(after, idx)
    frames = []
    for _ in range(2):
        with mj.Renderer(sim.model, 240, 320) as renderer:
            for _ in range(4):
                frames.append(images(renderer, sim.data))
    check(recorder.signature(sim.data)==t['signature'][j], 'Render changed physics')
    return dict(placement_id=pid, first_difference=True, ms=m,
                different_pixels=compare(a,b), rgb_max_difference=maximum(a,b),
                rendered_variation_in_context=max(maximum(frames[i//4*4], x)
                                                   for i,x in enumerate(frames)),
                rendered_variation_between_contexts=maximum(frames[0],frames[4]),
                archive_match_count=sum(maximum(a,x)==0 for x in frames),
                fresh_match_count=sum(maximum(b,x)==0 for x in frames),
                first_chunk_max_difference=float(abs(t['chunk'][idx]-u['chunk'][idx]).max()))


def main():
    with (DIR/SUB/'trials.csv').open() as f:
        rows = [one(row) for row in csv.DictReader(f)]
    check(len(rows)==20, 'Wrong number of placements')
    source = read(DIR/SUB/'metrics.json')['cp6_sanity']
    changed = [r for r in rows if r['first_difference']]
    report = dict(source=source, first_difference_cases=len(changed), renders_per_case=8,
                  equal_inputs_before_render=len(changed),
                  within_context_changes=sum(r['rendered_variation_in_context']>0 for r in changed),
                  between_context_changes=sum(r['rendered_variation_between_contexts']>0 for r in changed),
                  first_frame_maxima=Counter(r['rgb_max_difference'] for r in changed),
                  changed_cameras={c:sum(r['different_pixels'][c]>0 for r in changed) for c in CAMS})
    print(report)
    write_json(DIR/'render_check.json', dict(report, trials=rows))


if __name__ == '__main__':
    main()
