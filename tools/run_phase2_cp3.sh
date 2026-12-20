#!/usr/bin/env bash
# Run in the repository root. No policy training or held-out rollouts.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL="${MUJOCO_GL:-egl}" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
base="${PHASE2_CP3_BASE:-outputs/phase2/cp3}"
out="${PHASE2_CP3_RESULTS:-results/phase2/cp3}"
root="$base/v1"
export HF_HOME="${base}/hf"
jobs="${CP3_JOBS:-4}"
sim=.venv/bin/python
act=.venv-act/bin/python
mkdir -p "$root/reports" "$out"

check_ore_training_data() {
    local subset="$1"
    "$act" -m telepix.phase2.train "$root" "$subset" --check-only > "$root/reports/${subset}_ready.tmp"
    mv "$root/reports/${subset}_ready.tmp" "$root/reports/${subset}_ready.json"
}

build_ore_dataset() {
    local subset="$1"
    "$sim" -m telepix.phase2.collect "$subset" --root "$root" --jobs "$jobs"
    "$act" -m telepix.phase2.dataset "$root" "$subset"
    "$sim" -m telepix.phase2.collect "$subset" --root "$root" --physics --jobs "$jobs"
    if [[ "$subset" != dev_corrections ]]; then
        check_ore_training_data "$subset"
    fi
}

case "${1:-all}" in
    all)
        "$sim" -m telepix.phase2.collect controls --root "$root" --jobs "$jobs"
        for subset in dev_corrections pilot1 train10 train50; do
            build_ore_dataset "$subset"
        done
        "$sim" -m telepix.phase2.report --root "$root" --out "$out"
        "$act" -m tools.phase2_queue_check --root "$root" --out "$out"
        "$sim" -m tools.phase2_recovery_video --root "$root" --out "$out" ;;
    verify)
        "$sim" -m tools.verify_phase2_cp3 --root "$root" --out "$out" --jobs "$jobs"
        "$act" -m tools.phase2_queue_check --root "$root" --out "$out"
        for subset in pilot1 train10 train50; do check_ore_training_data "$subset"; done
        "$sim" -m telepix.phase2.report --root "$root" --out "$out" ;;
    ready)
        for subset in pilot1 train10 train50; do check_ore_training_data "$subset"; done
        "$sim" -m telepix.phase2.report --root "$root" --out "$out" ;;
    tests)
        "$act" -m unittest discover -s tests -v 2>&1 | tee "$out/tests-act.log"
        "$sim" -m unittest discover -s tests -v 2>&1 | tee "$out/tests-sim.log" ;;
    *) echo "Usage: bash tools/run_phase2_cp3.sh [all|ready|verify|tests]" >&2; exit 2 ;;
esac
