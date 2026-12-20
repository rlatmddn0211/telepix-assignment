"""Experiment 5. Continue the fixed 200k ACT for 50k, with transition-aware sampling."""
from collections import Counter
import fcntl
import json
from math import ceil
from pathlib import Path
import time

import torch

from ..act_smoke import build_policy
from ..cp3_raw import check, digest, write_json
from ..train_act import BATCH, _restore_rng, _rng_state, _seed, _update
from .cp5_export import MODEL
from .cp5_sources import CHECKPOINT, NORMALS, TRAIN
from .cp6_train import DEVICE, save, verify_optimizer
from .exp5_data import FORMAT, JOB, START, STEPS, build, settings
from .overnight import now
from .placements import freeze, read
from .train import apply_stats, batch, checkpoint, config, verified_data


def load_state(path):
    path = Path(path)
    marker = read(path.with_suffix('.json'))
    check(marker['sha256'] == digest(path), 'Damaged experiment 5 checkpoint')
    state = torch.load(path, map_location='cpu', weights_only=True)
    cfg = state['config']
    check(cfg['format'] == FORMAT and cfg['parent_sha256'] == CHECKPOINT
          and cfg['arm'] == marker['arm'] == 'recovery'
          and cfg['start'] == START and cfg['steps'] == STEPS
          and state['info']['split_sha256'] == TRAIN
          and START < state['updates'] == marker['global_step'] <= START+STEPS
          and marker['added'] == state['updates']-START
          and marker['target'] == START+STEPS and marker['samples'] == state['samples'],
          'Unexpected experiment 5 checkpoint')
    verify_optimizer(state['optimizer'], state['updates'])
    return state


def load_policy(path, device):
    saved = load_state(path)
    policy = build_policy(device)
    policy.load_state_dict(saved['model'], strict=True)
    policy.eval()
    policy.reset()
    policy.cp4_run = dict(saved['config'], updates=saved['updates'])
    return policy, saved['info']


def sample_counts(indices, n, recovery):
    counts = Counter(recovery.anchors[i-n]['variant'] for i in indices[indices>=n])
    counts['normal'] = int((indices < n).sum())
    return counts


def train(run):
    torch.set_num_threads(1)
    normal, hashes = verified_data(NORMALS, 'train50')
    parent = checkpoint(MODEL)
    pc = parent['config']
    apply_stats(normal, parent['info']['stats'])
    check(pc == config('train50', hashes, DEVICE, pc['parent_sha256'])
          and normal.info == parent['info'], 'Parent configuration or normalization changed')
    verify_optimizer(parent['optimizer'], START)
    info, n = normal.info, len(normal)
    recovery, plan, states = build(parent, verify=False)
    data = torch.utils.data.ConcatDataset([normal, recovery])
    cfg = settings(plan, pc)
    freeze(run/'config.json', cfg)
    existing = sorted(run.glob('step_*.json'))
    saved = load_state(existing[-1].with_suffix('.pt')) if existing else parent
    del parent
    done = saved['updates']-START if existing else 0
    counts = Counter(saved.get('samples', {}))
    if existing:
        check(saved['config'] == cfg and saved['info'] == info, 'Incompatible resume')
    check(torch.equal(saved['rng']['shuffle'], states[ceil(done*BATCH/n)])
          and counts == sample_counts(plan[:done], n, recovery), 'Incorrect resume cursor')
    if done == STEPS:
        write_json(run/'finished.json', read(existing[-1]))
        return
    generator = _seed(DEVICE)
    policy = build_policy(DEVICE)
    preset = policy.config.get_optimizer_preset()
    optimizer = preset.build(policy.get_optim_params())
    policy.load_state_dict(saved['model'], strict=True)
    optimizer.load_state_dict(saved['optimizer'])
    _restore_rng(saved['rng'], generator)
    del saved
    policy.train()
    print(now(), 'exp5 resume', START+done, 'target', START+STEPS, flush=True)
    start = last = time.monotonic()
    previous, loss = done, 0.
    for k in range(done+1, STEPS+1):
        ids = plan[k-1]
        inputs = batch(data, ids, DEVICE)
        terms = _update(policy, optimizer, inputs, preset.grad_clip_norm)
        loss += terms['loss']
        counts.update(sample_counts(ids, n, recovery))
        if k not in (1, 5, 10, 25, 50) and k % 100:
            continue
        current = time.monotonic()
        progress = dict(arm='recovery', updated_at=now(), global_step=START+k, added=k,
                        target=START+STEPS, samples=dict(counts), loss=loss/(k-previous),
                        last_loss=terms['loss'], grad_norm=terms['gradient_norm'],
                        seconds_per_step=(current-last)/(k-previous),
                        avg_seconds_per_step=(current-start)/(k-done),
                        peak_gpu_mb=round(torch.cuda.max_memory_allocated()/2**20))
        write_json(run/'progress.json', progress)
        print(json.dumps(progress), flush=True)
        last, previous, loss = current, k, 0.
        if k == 100 or k % 1000 == 0:
            generator.set_state(states[ceil(k*BATCH/n)])
            state = dict(config=cfg, info=info, samples=dict(counts), updates=START+k,
                         model=policy.state_dict(), optimizer=optimizer.state_dict(),
                         rng=_rng_state(generator, DEVICE))
            marker = save(run, state, progress)
    check(counts == Counter(normal=cfg['normal'], **cfg['recovery']), 'Sample count mismatch')
    write_json(run/'finished.json', marker)


if __name__ == '__main__':
    directory = JOB/'recovery'
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/'train.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(directory)

