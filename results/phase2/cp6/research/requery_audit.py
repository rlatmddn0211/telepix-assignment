"""Compare forecasts for the same tick. No network, policy execution or tuning."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
JOB = HERE.parents[3] / 'outputs/phase2/cp6/dual100k'
SOURCE = JOB / 'eval/base/300000/train50'


def collect(pid, config):
    folder = SOURCE / 'raw' / ('act_' + pid)
    files = json.loads((folder / 'audit.json').read_text())['files']
    for filename in ('trial.json', 'trace.npz'):
        assert hashlib.sha256((folder / filename).read_bytes()).hexdigest() == files[filename]
    trial = json.loads((folder / 'trial.json').read_text())
    assert trial['split'] == 'train' and trial['policy'] == config
    events = trial['events_ms']
    with np.load(folder / 'trace.npz', allow_pickle=False) as t:
        ms, queries, chunks, action, log = (t[k] for k in (
            'ms', 'query_ms', 'chunk', 'action', 'telemetry'))
    assert chunks.shape == (len(queries), 20, 7) and np.all(np.diff(queries) == 200)
    touched = np.maximum.accumulate(log[:, 16] > 0)
    for i, now in enumerate(queries[1:], 1):
        j = now // 50
        assert ms[j] == log[now - 1, 0] == now and queries[i - 1] + 4 * 50 == now
        if now >= events.get('seat', np.inf):
            break
        if abs(action[j - 1, 6] - 0.032) > 0.0005:
            continue
        # Neither the group nor the terminal outcome is a deployed signal.
        if now >= events.get('grasp', np.inf) and min(log[now - 1, 2:4]) > 0:
            group = 'confirmed_loaded'
        elif not touched[now - 1]:
            group = 'never_touched'
        else:
            group = 'other_after_contact'
        old, new = chunks[i - 1, 4, 6], chunks[i, 0, 6]
        yield dict(placement_id=pid, query_ms=now, previous_command=action[j - 1, 6],
                   old_forecast=old, new_forecast=new, drop=old - new,
                   group=group, terminal=trial['failure'], last_query=int(i == len(queries) - 1))


if __name__ == '__main__':
    cfg = json.loads((SOURCE / 'config.json').read_text())
    assert cfg['checkpoint'] == json.loads((JOB / 'base/finished.json').read_text())['sha256']
    assert len(set(cfg['placements'])) == 50 and cfg['execute'] == 4
    rows = [r for pid in cfg['placements'] for r in collect(pid, cfg)]
    with (HERE / 'requery_train.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for label, subset in (
        ('never_touched', [r for r in rows if r['group'] == 'never_touched']),
        ('confirmed_loaded, last query, slip', [r for r in rows if r['group'] == 'confirmed_loaded'
                                               and r['last_query'] and r['terminal'] == 'slip']),
    ):
        print(label, 'queries', len(subset), 'episodes', len({r['placement_id'] for r in subset}),
              'min/max', min(r['drop'] for r in subset), max(r['drop'] for r in subset))
        print(max(subset, key=lambda r: r['drop']))

