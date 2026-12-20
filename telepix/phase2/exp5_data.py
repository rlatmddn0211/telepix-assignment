"""Experiment 5. Re-index existing expert continuations, same CP6 50k sample slots."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from ..act_smoke import CAMERAS, CHUNK, EXECUTE, STATE
from ..cp3_raw import check, digest
from ..train_act import BATCH
from . import cp6_data as cp6
from .cp5_branches import jsonlines, records
from .cp5_export import MODEL, _arrays
from .cp5_sources import CHECKPOINT, TRAIN
from .exp5_physics import JOB
from .placements import freeze, read
from .train import checkpoint

ROOT = cp6.ROOT
START, STEPS = cp6.START, 50_000
QUOTAS = dict(original=20_000, minus=9_000, plus=9_000, center=2_000)
SEED = 20261220
FORMAT = 'oresat-act-exp5-v1'


def physics():
    report = read(JOB/'physics.json')
    check(report['passed'] and report['episodes'] == 264 and report['parent_sha256'] == CHECKPOINT
          and report['physical_sha256'] == digest(ROOT/'physical.jsonl')
          and report['matched_sha256'] == digest(ROOT/'matched/anchors.jsonl')
          and report['rows_sha256'] == digest(JOB/'physics.jsonl')
          and report['script_sha256'] == digest(Path(__file__).with_name('exp5_physics.py'))
          and report['min_strict_ms'] >= 1000 and report['max_error_mm'] <= .05,
          'Re-run the experiment 5 physics check')
    return {r['id']: r['inverse_sha256'] for r in records(JOB/'physics.jsonl')}


def windows(r, ms, phases, source_indices):
    """Index all eligible starts in the two subsequent physical intervals."""
    descend = r['metrics']['descend_start_ms']
    grasp, hold = (r['events_ms'][k] for k in ('grasp', 'hold'))
    check(ms[0] == r['branch_ms'] and len(ms) == r['length'] == len(phases)
          and np.array_equal(ms, ms[0]+50*np.arange(len(ms)))
          and ms[0] < descend < grasp < hold < ms[-1], 'Bad continuation clock')
    original = r['variant'] == 'original'
    for i in range(0, len(ms)-CHUNK+1, EXECUTE):
        if i in source_indices:
            stage = 'retained'
        elif not original and descend <= ms[i] < grasp:
            stage = 'rejoin'
        elif grasp <= ms[i] < hold:
            stage = 'loaded'
        else:
            continue
        yield dict(id=r['id'], placement_id=r['placement_id'], variant=r['variant'],
                   radius_mm=r['radius_mm'], index=i, ms=int(ms[i]), stage=stage,
                   phase=phases[i], offset_ms=int(ms[i]-descend))


def reindex(data, matched):
    replayed = physics()
    old = defaultdict(set)
    for a in matched:
        old[a['id']].add(a['index'])
    check(old.keys() == replayed.keys(), 'Replay set mismatch')
    physical = {r['id']:r for r in records(ROOT/'physical.jsonl')}
    rows, phase_map = [], {}
    for name, starts in sorted(old.items()):
        r = physical[name]
        check(r['readback_sha256'] == replayed[name] and r['success'] and r['replay_passed']
              and r['native_replay'] and r['placement_id'].startswith('train_'), 'Wrong physical source')
        with np.load(ROOT/'branches'/name/'trace.npz') as trace:
            ms = trace['ms'][:-1]
            phases = phase_map[name] = trace['phase'].tolist()
            check(np.array_equal(trace['query_ms'], ms[::EXECUTE])
                  and np.array_equal(trace['rgb_ms'], ms), 'Missing frame or query')
        items = list(windows(r, ms, phases, starts))
        check({a['index'] for a in items if a['stage']=='retained'} == starts
              and sum(a['stage']=='loaded' for a in items) == 10
              and sum(a['stage']=='rejoin' for a in items) == (0 if r['variant']=='original' else 10)
              and any(a['phase']=='descend' and a['offset_ms']==0 for a in items)
              and any(a['phase']=='lift' and a['stage']=='loaded' for a in items),
              'Missing original or transition windows')
        rows.extend(items)
    counts = Counter(a['stage'] for a in rows)
    check(counts == Counter(retained=1632, rejoin=2240, loaded=2640), 'Unexpected coverage')
    data.anchors = rows
    return phase_map


def verify_windows(data):
    """Compare every selected RGB, state and 20-step target to the replayed source."""
    last = None
    for j, a in enumerate(data.anchors):
        name, i = a['id'], a['index']
        if last != name:
            row = data.episodes[name]
            states, actions, images = _arrays(ROOT, row)
            data.load(name)
            recovered = data.denormalize_action(data._actions).numpy()
            check(sha256(recovered.tobytes()).hexdigest() == row['readback_sha256']
                  and abs(recovered-actions).max() <= 5e-7, 'Replayed actions changed')
            last = name
        sample = data[j]
        check(set(sample) == {*CAMERAS, STATE, 'action', 'action_is_pad'}
              and not sample['action_is_pad'].any() and i % EXECUTE == 0
              and 0 <= i <= len(states)-CHUNK
              and np.array_equal(data.denormalize_action(sample['action']).numpy(), recovered[i:i+CHUNK])
              and torch.equal(sample[STATE], (torch.from_numpy(states[i])-data.means[STATE])/data.scales[STATE]),
              'Time, padding, action or feature mismatch')
        for key in CAMERAS:
            check(np.array_equal(sample[key].permute(1, 2, 0).numpy(), images[key][i].astype('f4')/255),
                  'Camera mismatch')
    return dict(windows=len(data), images=2*len(data), action_tokens=CHUNK*len(data))


def key(a):
    return a['id'], a['index']


def schedule(reference, n, old, rows):
    """Replace individual repeats, keeping each original episode in its CP6 batch slot.

    Signed synthetic siblings are a single draw. They always move together to
    the same relative tick in their respective episode. No joining of traces.
    """
    rng = np.random.default_rng(SEED)
    mixed = reference.copy()
    lookup = {key(a):i for i, a in enumerate(rows)}
    pools = defaultdict(list)
    for i, a in enumerate(rows):
        pools[a['id'], a['stage']].append(i)
    slots = defaultdict(list)
    for i, col in zip(*np.where(reference >= n), strict=True):
        a = old[reference[i, col]-n]
        slots[key(a)].append((i, col))
    check(len(slots) == 1632 and len(lookup) == len(rows), 'Duplicate or missing anchor')
    cursor, pending = Counter(), {}
    for tag, occurrences in sorted(slots.items()):
        a = rows[lookup[tag]]
        role, name = a['variant'], a['id']
        if role == 'plus':
            continue
        paired = role == 'minus'
        if paired:
            other = name.replace('_minus_', '_plus_')
            mates = slots[(other, a['index'])]
            check(len(mates) == len(occurrences)
                  and all(i//5 == j//5 for (i,_),(j,_) in zip(occurrences, mates, strict=True)),
                  'Broken signed block')
        for pos in rng.permutation(len(occurrences)):
            # Rotate the extra repeat through the strata for non-multiples of four.
            cycle = cursor[role] % 4
            cursor[role] += 1
            if cycle == 3:
                stage = 'loaded'
            elif role != 'original' and cycle == 2:
                stage = 'rejoin'
            else:
                stage = 'retained'
            pick = lookup[tag]
            if stage != 'retained':
                pool = (name, stage)
                if not pending.get(pool):
                    pending[pool] = rng.permutation(pools[pool]).tolist()
                pick = pending[pool].pop()
            mixed[occurrences[pos]] = n + pick
            if paired:
                mate = lookup[(other, rows[pick]['index'])]
                check(all(rows[pick][k] == rows[mate][k] for k in
                          ('placement_id', 'stage', 'offset_ms', 'ms', 'phase', 'radius_mm')),
                      'Asymmetric sibling target')
                mixed[mates[pos]] = n + mate
    check(np.array_equal(mixed < n, reference < n)
          and np.array_equal(mixed[mixed < n], reference[reference < n])
          and all(old[x-n]['id'] == rows[y-n]['id']
                  for x,y in zip(reference[reference>=n], mixed[mixed>=n], strict=True)),
          'Changed normal examples or recovery families')
    return mixed

def exposures(rows, plan, n, phase_map):
    draws = plan[plan>=n]-n
    counts = Counter(draws.tolist())
    roles, stages, starts, early, late = [Counter() for _ in range(5)]
    for k, count in counts.items():
        a = rows[k]
        roles[a['variant']] += count
        stages[a['stage']] += count
        starts[a['phase']] += count
        phases = phase_map[a['id']][a['index']:a['index']+CHUNK]
        for slot, phase in enumerate(phases):
            (early if slot < EXECUTE else late)[phase] += count
    check(len(counts) == len(rows) and roles == QUOTAS
          and stages == Counter(retained=25000, rejoin=5000, loaded=10000)
          and starts['lift'] > 0 and early['lift'] > 0 and early['descend'] > 0,
          'Recovery sampling mismatch')
    return dict(variants=dict(roles), stages=dict(stages), phase=dict(starts),
                first_four=dict(early), remaining_sixteen=dict(late),
                used_indices=len(counts), min_draws=min(counts.values()), max_draws=max(counts.values()))


def build(parent, verify=True):
    check(digest(MODEL) == CHECKPOINT and parent['info']['split_sha256'] == TRAIN, 'Wrong parent')
    info = parent['info']
    data, matched = cp6.matched_data(info)
    n = info['rows']
    normal, states = cp6.normal_plan(n, parent['rng']['shuffle'])
    reference = cp6.mix(normal, matched, data, info)
    source_cfg = read(cp6.JOB/'recovery/config.json')
    check(source_cfg['schedule_sha256'] == sha256(reference.tobytes()).hexdigest()
          and source_cfg['parent_sha256'] == CHECKPOINT, 'Original 100k sampling order changed')
    old = data.anchors
    phase_map = reindex(data, matched)
    plan = schedule(reference[:STEPS], n, old, data.anchors)
    report = exposures(data.anchors, plan, n, phase_map)
    jsonlines(JOB/'anchors.jsonl', data.anchors)
    bindings = dict(parent_sha256=CHECKPOINT, split_sha256=TRAIN, source_verified=digest(cp6.JOB/'verified.json'),
                    schedule_sha256=sha256(plan.tobytes()).hexdigest(),
                    reference_sha256=source_cfg['schedule_sha256'], physics_sha256=digest(JOB/'physics.json'),
                    anchors_sha256=digest(JOB/'anchors.jsonl'), code_sha256=digest(__file__))
    report.update(bindings, normal=STEPS*BATCH-len(plan[plan>=n]), passed=True,
                  episodes=len(phase_map), parents=len({a['placement_id'] for a in data.anchors}),
                  steps=STEPS, seed=SEED, optimizer_steps=0)
    if verify:
        checked = verify_windows(data)
        freeze(JOB/'verified.json', dict(report, checked=checked))
    else:
        check(read(JOB/'verified.json') == dict(report, checked=dict(
            windows=len(data), images=2*len(data), action_tokens=CHUNK*len(data))), 'Unverified index')
    return data, plan, states


def settings(plan, original):
    files = ('exp5_train.py', 'exp5_data.py', 'exp5_physics.py', 'cp6_train.py',
             'cp6_data.py', 'cp6_mix.py', 'cp5_a_dataset.py', 'cp5_export.py')
    return dict(format=FORMAT, arm='recovery', experimental=True, cp5_approved=False,
                parent_sha256=CHECKPOINT, start=START, steps=STEPS, batch=BATCH,
                normal=STEPS*BATCH-sum(QUOTAS.values()), recovery=QUOTAS, chunk=CHUNK,
                execute=EXECUTE, lr=1e-5, device='cuda', seed_mix=SEED, cp4=original,
                verified_sha256=digest(JOB/'verified.json'),
                schedule_sha256=sha256(plan.tobytes()).hexdigest(),
                code={k:digest(Path(__file__).with_name(k)) for k in files})


if __name__ == '__main__':
    torch.set_num_threads(1)
    build(checkpoint(MODEL))
    print(read(JOB/'verified.json'))

