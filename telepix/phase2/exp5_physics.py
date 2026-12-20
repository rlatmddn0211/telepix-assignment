"""Re-run CP5 inverse expert actions in MuJoCo for the matched train families."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ..cp3_raw import check, digest
from . import recorder
from .cp5_a_collect import ROOT, inverse_replay
from .cp5_branches import records, jsonlines
from .cp5_sources import CHECKPOINT, PARENTS
from .placements import freeze

JOB = Path('outputs/phase2/exp5')


def run_one(row):
    source = PARENTS/'raw'/row['parent_id']
    folder = ROOT/'branches'/row['id']
    check(digest(source/'audit.json') == row['parent_sha256']
          and digest(folder/'audit.json') == row['source'], 'Broken episode binding')
    meta, parent = recorder.load(source)
    trial, trace = recorder.load(folder)
    check(meta['policy']['checkpoint'] == CHECKPOINT and trial['success']
          and trial['id'] == row['id'] and trial['handover_signature'] == trace['signature'][0]
          and trial['placement_id'] == meta['placement_id'] and meta['split'] == 'train',
          'Non-training or mismatched replay')
    replay = inverse_replay(row, meta, parent, trace, row, row['handover_signature'])
    result = replay['inverse']
    check(replay['replay_passed'] and replay['readback_sha256'] == row['readback_sha256']
          and result['events_ms'] == row['inverse']['events_ms'], 'Inverse replay mismatch')
    return dict(id=row['id'], inverse_sha256=replay['readback_sha256'], strict_ms=result['strict_ms'],
                error_mm=result['max_verify_error_mm'], elapsed_ms=result['elapsed_ms'])


def main():
    names = {a['id'] for a in records(ROOT/'matched/anchors.jsonl')}
    rows = [r for r in records(ROOT/'physical.jsonl') if r['id'] in names]
    check(len(rows) == len(names) == 264, 'Unexpected physical cohort')
    results = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        for i, result in enumerate(pool.map(run_one, rows), 1):
            results.append(result)
            if i % 20 == 0:
                print(i, 'of', len(rows), flush=True)
    jsonlines(JOB/'physics.jsonl', results)
    report = dict(passed=True, episodes=len(results), parent_sha256=CHECKPOINT,
                  physical_sha256=digest(ROOT/'physical.jsonl'),
                  matched_sha256=digest(ROOT/'matched/anchors.jsonl'),
                  rows_sha256=digest(JOB/'physics.jsonl'), script_sha256=digest(__file__),
                  min_strict_ms=min(r['strict_ms'] for r in results),
                  max_error_mm=max(r['error_mm'] for r in results))
    freeze(JOB/'physics.json', report)
    print(report)


if __name__ == '__main__':
    main()
