#!/usr/bin/env bash
# Run from any directory. The trainer continues from the latest complete epoch.
set -euo pipefail
cd "$(dirname "$0")/.."
export MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HOME="$PWD/outputs/phase2/cp3/hf"
job=outputs/phase2/cp4/act200k
mkdir -p "$job"
case "${1:-status}" in
    status)
        exec .venv/bin/python -m telepix.phase2.overnight --status
        ;;
    train)
        exec >> "$job/train.log" 2>&1
        for attempt in 1 2 3; do
            echo "$(date -u) Starting 200k schedule, attempt $attempt"
            if .venv-act/bin/python -u -m telepix.phase2.overnight; then
                exit 0
            fi
            echo "$(date -u) Trainer exited with an error"
            if (( attempt < 3 )); then sleep 30; fi
        done
        exit 1
        ;;
    eval)
        exec .venv-act/bin/python -u -m telepix.phase2.overnight_eval >> "$job/eval.log" 2>&1
        ;;
    *)
        echo "Usage: bash tools/run_phase2_200k.sh [status|train|eval]" >&2
        exit 2
esac
