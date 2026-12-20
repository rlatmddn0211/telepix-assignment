"""Read-only CP6 coverage check. Count query starts, never optimizer repeats."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3] / 'outputs/phase2/cp5/a_v2'
WIDTH_MM, STEP_MS, EXEC, HORIZON = 83, 50, 4, 20


def read(path):
    return json.loads(path.read_text())


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def verify(path, digest):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, path


def sources():
    view, dataset = ROOT / 'matched', ROOT / 'dataset'
    manifest = read(view / 'manifest.json')
    verify(view / 'anchors.jsonl', manifest['anchors_sha256'])
    verify(dataset / 'anchors.jsonl', manifest['source_anchors_sha256'])
    verify(ROOT / 'physical.jsonl', read(dataset / 'manifest.json')['physical_sha256'])
    anchors = records(dataset / 'anchors.jsonl')
    matched = defaultdict(set)
    for r in records(view / 'anchors.jsonl'):
        a = anchors[r['source_index']]
        assert all(a[k] == r[k] for k in ('id', 'index', 'variant', 'stage'))
        assert a['valid'] == HORIZON and a['placement_id'].startswith('train_')
        matched[r['id']].add(r['index'])
    assert len(matched) == manifest['episodes'] == 264
    assert sum(map(len, matched.values())) == manifest['rows'] == 1632
    physical = {r['id']: r for r in records(ROOT / 'physical.jsonl')}
    for name, starts in sorted(matched.items()):
        yield inspect(physical[name], starts)


def inspect(r, starts):
    assert r['success'] and r['inverse']['success'] and r['native_replay']
    folder = ROOT / 'branches' / r['id']
    verify(folder / 'audit.json', r['source'])
    verify(folder / 'trace.npz', read(folder / 'audit.json')['files']['trace.npz'])
    with np.load(folder / 'trace.npz', allow_pickle=False) as t:
        ms, phase, log = t['ms'][:-1], t['phase'], t['telemetry']
        assert len(ms) == len(phase) == r['length']
        assert np.array_equal(ms, r['branch_ms'] + STEP_MS * np.arange(len(ms)))
        assert np.array_equal(t['rgb_ms'], ms)
        assert np.array_equal(t['query_ms'], ms[::EXEC])
        assert not t['limited'].any()
    m, e = r['metrics'], r['events_ms']
    assert m['align_start_ms'] < m['descend_start_ms'] < e['grasp'] < e['lift'] < e['hold']
    candidates = set(range(0, len(ms) - HORIZON + 1, EXEC))
    assert starts <= candidates
    out = {k: r[k] for k in ('id', 'placement_id', 'variant')}
    out['indexed_total'] = len(starts)
    for stage in ('align', 'descend'):
        moment = m[stage + '_start_ms']
        i = (moment - r['branch_ms']) // STEP_MS
        assert i in candidates and ms[i] == moment
        measurement = log[moment - r['branch_ms'] - 1]
        dx, dy = measurement[12:14] - measurement[9:11]
        assert measurement[0] == moment and np.allclose([dx, dy], m[stage + '_delta_mm'])
        out[stage + '_indexed'] = int(i in starts)
        out[stage + '_dx_mm'] = dx
        out[stage + '_dy_mm'] = dy
        out[stage + '_z_mm'] = measurement[11]
        out[stage + '_margin_mm'] = (measurement[1] - WIDTH_MM) / 2 - abs(dx)
    # These are physical event intervals. The scripted action 'lift' is a subset.
    windows = {
        'down_to_grasp': {i for i in candidates if m['descend_start_ms'] <= ms[i] < e['grasp']},
        'grasp_to_hold': {i for i in candidates if e['grasp'] <= ms[i] < e['hold']},
        'phase_lift': {i for i in candidates if phase[i] == 'lift'},
    }
    for name, indices in windows.items():
        out[name + '_possible'] = len(indices)
        out[name + '_indexed'] = len(indices & starts)
    return out


if __name__ == '__main__':
    rows = list(sources())
    with (HERE / 'coverage_train.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for label, sample in (
        ('original', [r for r in rows if r['variant'] == 'original']),
        ('synthetic', [r for r in rows if r['variant'] != 'original']),
        ('center only', [r for r in rows if r['variant'] == 'center']),
        ('all', rows),
    ):
        print(label, len(sample), 'placements', len({r['placement_id'] for r in sample}))
        print({k: sum(r[k] for r in sample) for k in rows[0] if 'indexed' in k or 'possible' in k})
        for stage in ('align', 'descend'):
            print(stage, 'negative margin', sum(r[stage + '_margin_mm'] < 0 for r in sample),
                  'largest |dx|, |dy|', [max(abs(r[stage + suffix]) for r in sample)
                                         for suffix in ('_dx_mm', '_dy_mm')])
        print('max |change in z|', max(abs(r['align_z_mm'] - r['descend_z_mm']) for r in sample))

