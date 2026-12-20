"""Offline check of measured jaw gap at similar closure commands on train50 only."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent
JOB = OUT.parents[3] / 'outputs/phase2/cp6/dual100k'
ARM = JOB/'eval/base/300000/train50'
CONFIG = json.loads((ARM/'config.json').read_text())
assert len(set(CONFIG['placements'])) == 50 and CONFIG['execute'] == 4
assert CONFIG['checkpoint'] == json.loads((JOB/'base/finished.json').read_text())['sha256']


def collect(pid):
    folder = ARM/'raw'/('act_'+pid)
    files = json.loads((folder/'audit.json').read_text())['files']
    for name in ('trial.json', 'trace.npz'):
        assert hashlib.sha256((folder/name).read_bytes()).hexdigest() == files[name]
    episode = json.loads((folder/'trial.json').read_text())
    assert episode['split'] == 'train' and episode['policy'] == CONFIG
    e = episode['events_ms']
    with np.load(folder/'trace.npz', allow_pickle=False) as t:
        ms, z, action, states, queries = (t[n] for n in ('ms','telemetry','action','state','query_ms'))
    # At the start of a step, only the previous command has executed.
    for interval, ticks in ((50, ms[6:-1]), (200, queries)):
        seen = set()
        for m in ticks:
            if m >= e.get('seat', ms[-1]):
                break
            i = m//50
            assert ms[i] == m and z[m-1,0] == m
            prev = action[i-1,6]
            if abs(prev - .032) > .0005:
                continue
            if m >= e.get('grasp', np.inf) and min(z[m-1,2:4]) > 0:
                group = 'confirmed_loaded'
            elif not z[:m,16].any():
                group = 'never_touched'
            else:
                group = 'other_after_contact'
            if group in seen:
                continue
            seen.add(group)
            gap = states[i,6]*1000
            assert abs(gap-z[m-1,1]) < 1e-7
            yield dict(interval_ms=interval, placement_id=pid, time_ms=m, group=group,
                       previous_closure=prev, gap_mm=gap)


if __name__ == '__main__':
    data = [r for pid in CONFIG['placements'] for r in collect(pid)]
    with (OUT/'gap_train50.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    for interval in (50,200):
        for group in ('confirmed_loaded', 'never_touched', 'other_after_contact'):
            samples = [r['gap_mm'] for r in data if r['interval_ms']==interval and r['group']==group]
            print(interval,group,len(samples),np.round(np.percentile(samples,[0,50,100]),5))

