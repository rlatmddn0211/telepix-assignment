"""Publish verified, unranked experiment 5 checkpoints and per-placement observations."""
import argparse
from collections import Counter
import csv
from pathlib import Path

import torch

from telepix.cp3_raw import check, digest, write_json
from telepix.phase2.exp5_data import JOB, STEPS, START, QUOTAS, BATCH
from telepix.phase2.exp5_eval import TASKS, REPORTS, inputs, audit_requests
from telepix.phase2.exp5_train import load_state
from telepix.phase2.placements import read, ROOT
from telepix.phase2.recorder import verify

EVENTS = ('touch', 'grasp', 'liftoff', 'lift', 'hold', 'transfer', 'align', 'seat',
          'release', 'retreat', 'staged', 'strict')


def csv_file(path, rows):
    tmp = path.with_suffix('.part')
    with tmp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def audit(task, report):
    rows, cfg = inputs(ROOT, JOB, task, 'cuda')
    path, out = task.checkpoint(JOB), task.out(JOB)
    state = load_state(path)
    marker = read(path.with_suffix('.json'))
    added = task.step - START
    samples = dict(normal=added*BATCH-added*4//5, **{k: v*added//STEPS for k, v in QUOTAS.items()})
    check(state['config'] == read(path.parent/'config.json') and marker['samples'] == samples
          and state['info']['stats'] == cfg['stats']
          and all(torch.isfinite(x).all() for x in state['model'].values()),
          'Weights, sample counts or normalization mismatch')
    del state
    check(report == read(out/'metrics.json') and report['attempts'] == len(rows) == 20
          and report['sha256'] == cfg['checkpoint'] and read(out/'config.json') == cfg,
          'Stale evaluation metrics')
    trials, events = [], Counter()
    for row in rows:
        pid = row['placement_id']
        folder = out/'raw'/('act_'+pid)
        trial = verify(folder)
        pad = audit_requests(folder, row, cfg)
        times = trial['events_ms']
        check(pad == (pid in report['physical_contact_ids']) and trial['success'] == ('strict' in times),
              'Contact or strict mismatch')
        events.update(times.keys())
        trials.append(dict(placement=pid, x_um=row['xy_um'][0], y_um=row['xy_um'][1],
                           success=int(trial['success']), terminal=trial['failure'] or 'success',
                           duration_ms=trial['elapsed_ms'], pad_contact=int(pad),
                           **{k+'_ms': times.get(k) for k in EVENTS},
                           audit_sha256=digest(folder/'audit.json')))
    check(events == Counter(report['reached'])
          and Counter(r['terminal'] for r in trials) == Counter(report['reasons'])
          and sum(r['success'] for r in trials) == report['successes']
          and sum(r['pad_contact'] for r in trials) == report['diagnostics']['physical_contact'],
          'Trial summary totals mismatch')
    dest = REPORTS/f'step_{task.step}.csv'
    csv_file(dest, trials)
    return dict(added=added, global_step=task.step, checkpoint=str(path), sha256=digest(path),
                trials=dest.name, trials_sha256=digest(dest), attempts=len(trials))


def main(partial):
    torch.set_num_threads(1)
    summary = read(JOB/'evaluation.json')
    records = {s['step']: s for s in summary['results']}
    check(not summary['failed'] and len(records) == summary['completed'] and records,
          'Missing or failed validations')
    if not partial:
        check(len(records) == len(TASKS) == 10 and not summary['pending']
              and read(JOB/'recovery/finished.json') == read(JOB/'recovery/step_250000.json'),
              'Training or evaluation incomplete')
    rows = []
    for task in TASKS:
        if task.step in records:
            rows.append(audit(task, records[task.step]))
            print(task.step, 'checkpoint verified, 20 trials audited', flush=True)
    csv_file(REPORTS/'checkpoints.csv', rows)
    write_json(REPORTS/'audit.json', dict(complete=len(rows)==len(TASKS), check_count=len(rows),
               trials=sum(x['attempts'] for x in rows), index_sha256=digest(REPORTS/'checkpoints.csv'),
               schedule_sha256=read(JOB/'verified.json')['schedule_sha256'], final_selection=None))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--partial', action='store_true', help='Audit available milestones only')
    main(parser.parse_args().partial)
