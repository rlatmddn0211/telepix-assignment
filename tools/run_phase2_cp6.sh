#!/usr/bin/env bash
# Each worker owns one advisory lock. Logs survive terminal disconnection.
set -euo pipefail
cd "$(dirname "$0")/.."
export MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HOME="$PWD/outputs/phase2/cp3/hf"
export PYTHONPATH="$PWD"
job=outputs/phase2/cp6/dual100k
mkdir -p "$job/logs"
mode=${1:-status}
case "$mode" in
    status)
        tmux list-sessions -F '#S' 2>/dev/null | grep '^ore6' || true
        for arm in base recovery; do
            if [[ -e "$job/$arm/progress.json" ]]; then
                cat "$job/$arm/progress.json"
            else
                echo "$arm awaiting first step"
            fi
        done
        if [[ -e "$job/evaluation.json" ]]; then head -n 6 "$job/evaluation.json"; fi
        exit 0 ;;
    start)
        if [[ ! -e "$job/verified.json" ]]; then
            .venv-act/bin/python -u -m telepix.phase2.cp6_data
        fi
        for role in base recovery eval; do
            if ! tmux has-session -t "=ore6$role" 2>/dev/null; then
                tmux new-session -d -s "ore6$role" -c "$PWD" "bash tools/run_phase2_cp6.sh $role"
            fi
        done
        exit 0 ;;
    base|recovery) command=(telepix.phase2.cp6_train "$mode") ;;
    eval) command=(telepix.phase2.cp6_eval) ;;
    *) echo "Usage: bash tools/run_phase2_cp6.sh [start|status|base|recovery|eval]" >&2; exit 2 ;;
esac
exec >> "$job/logs/$mode.log" 2>&1
for attempt in 1 2 3; do
    echo "$(date -u) starting $mode attempt $attempt"
    if .venv-act/bin/python -u -m "${command[@]}"; then
        echo "$(date -u) $mode complete"
        exit 0
    fi
    echo "$(date -u) $mode failed on attempt $attempt"
    if (( attempt < 3 )); then sleep 30; fi
done
exit 1
