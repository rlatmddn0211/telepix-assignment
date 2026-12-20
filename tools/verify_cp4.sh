#!/usr/bin/env bash
# CP4 integration checks using the local CP3 training data. No held-out rollouts.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=egl HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HOME="$PWD/outputs/cp3/hf"
root="${1:-outputs/cp4_recheck}"
if [[ -e "$root" ]]; then
    printf 'Choose a fresh output directory. Already exists: %s\n' "$root" >&2
    exit 1
fi
mkdir -p "$root"
act=.venv-act/bin/python

"$act" -m unittest discover -s tests -v 2>&1 | tee "$root/tests.log"
.venv/bin/python -m tools.verify_cp4_control --jobs "${CP4_JOBS:-4}" --out "$root/control.json"

# Independent processes exercise a genuine restart and its uninterrupted reference.
"$act" -m telepix.train_act train10 --run "$root/train/resumed" --epochs 1 --smoke-batches 2
"$act" -m telepix.train_act train10 --run "$root/train/resumed" --epochs 2 --smoke-batches 2 --resume
"$act" -m telepix.train_act train10 --run "$root/train/continuous" --epochs 2 --smoke-batches 2
"$act" -m telepix.cp4_checkpoint "$root/train" --out "$root/training.json"
"$act" -m telepix.train_act train100 --run "$root/train/history100" --epochs 1 --history --smoke-batches 1
"$act" -m telepix.train_act train10 --run "$root/train/one_epoch" --epochs 1
"$act" -m telepix.rollout_act "$root/train/one_epoch/latest.pt" --out "$root/rgb_rollout" --split train10
"$act" -m tools.verify_cp4_policy --root "$root" --out "$root/rollout.json"
