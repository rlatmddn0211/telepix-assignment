#!/usr/bin/env bash
# Run from repository root. No downloads, optimizer steps, validation or final task rollouts.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL="${MUJOCO_GL:-egl}" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
base="${CP3_BASE:-outputs/cp3}"
export HF_HOME="$PWD/$base/hf"
jobs="${CP3_JOBS:-4}"
sim=.venv/bin/python
act=.venv-act/bin/python
root="$base/v1"

cp3_export_and_check() {
    local folder="$1" subset="$2"
    "$act" -m telepix.cp3_dataset export "$folder" "$subset"
    "$act" -m telepix.cp3_dataset verify "$folder" "$subset"
    "$sim" -m telepix.cp3_physics "$folder" "$subset" --jobs "$jobs"
    "$act" -m telepix.act_smoke "$folder/$subset" --out "$folder/reports/${subset}_act.json"
}

cp3_phase() {
    case "$1" in
        pilot)
            "$sim" -m telepix.collect_cp3 "$base/pilot" pilot
            cp3_export_and_check "$base/pilot" pilot ;;
        splits) "$sim" -m telepix.splits --root "$root" ;;
        dev) "$sim" -m telepix.collect_cp3 "$root" dev --jobs "$jobs" ;;
        train10|train100)
            "$sim" -m telepix.collect_cp3 "$root" "$1" --jobs "$jobs"
            cp3_export_and_check "$root" "$1" ;;
        report)
            "$sim" -m telepix.cp3_report --root "$root" --out "$root/reports/summary"
            "$sim" -m telepix.cp3_hold "$root" "$root/reports/summary/hold.json"
            "$sim" -m telepix.cp3_preview "$root" "$root/reports/summary/demo.mp4" ;;
        *) echo "Usage: bash tools/run_cp3.sh [pilot|splits|dev|train10|train100|report|all]" >&2; exit 2 ;;
    esac
}

if [[ "${1:-all}" == all ]]; then
    for phase in pilot splits dev train10 train100 report; do
        cp3_phase "$phase"
    done
else
    cp3_phase "$1"
fi
