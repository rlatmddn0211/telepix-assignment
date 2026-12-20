#!/usr/bin/env bash
# Experiment 5 only. Logs, checkpoints and validation traces stay separate from CP6.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD" MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HOME="$PWD/outputs/phase2/cp3/hf"
job=outputs/phase2/exp5
mkdir -p "$job/logs"
mode=${1:-status}
case "$mode" in
    prepare)
        .venv-act/bin/python -u -m telepix.phase2.cp6_data
        .venv/bin/python -u -m telepix.phase2.exp5_physics
        .venv-act/bin/python -u -m telepix.phase2.exp5_data ;;
    start)
        if [[ ! -e "$job/verified.json" ]]; then
            bash tools/run_phase2_exp5.sh prepare > "$job/logs/prepare.log" 2>&1
        fi
        for task in train eval; do
            if ! tmux has-session -t "=ore5${task}" 2>/dev/null; then
                tmux new-session -d -s "ore5${task}" -c "$PWD" "bash tools/run_phase2_exp5.sh $task"
            fi
        done ;;
    train|eval)
        exec >> "$job/logs/$mode.log" 2>&1
        for attempt in 1 2 3; do
            echo "$(date -u) starting $mode attempt $attempt"
            if .venv-act/bin/python -u -m "telepix.phase2.exp5_$mode"; then
                echo "$(date -u) $mode complete"
                exit 0
            fi
            echo "$(date -u) $mode failed on attempt $attempt"
            if ((attempt < 3)); then sleep 30; fi
        done
        exit 1 ;;
    status)
        tmux list-sessions -F '#S' 2>/dev/null | grep '^ore5' || true
        for f in recovery/progress.json recovery/finished.json; do
            if [[ -e "$job/$f" ]]; then cat "$job/$f"; fi
        done
        for f in train eval; do
            if [[ -e "$job/logs/$f.log" ]]; then tail -n 2 "$job/logs/$f.log"; fi
        done ;;
    *) echo "Usage: bash tools/run_phase2_exp5.sh [prepare|start|train|eval|status]" >&2; exit 2 ;;
esac
