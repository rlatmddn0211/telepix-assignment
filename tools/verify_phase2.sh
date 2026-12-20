#!/usr/bin/env bash
# Isolated CP1 and CP2 reproduction using the already prepared CAD and robot assets.
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
python=.venv/bin/python
if [[ ! -x "$python" || ! -f assets/a0912_2f85.xml || ! -f assets/vendor/oresat/inhibit_clamp.obj ]]; then
    echo "Prepare the simulation and seven meshes as described in docs/PHASE2_REPRODUCE.md." >&2
    exit 1
fi
mkdir -p outputs/phase2
base=$(mktemp -d outputs/phase2/recheck-XXXXXXXX)
raw=$base/outputs
pub=$base/results
echo "Phase 2 reproduction directory    $base"
mkdir -p "$pub/cp2"
for pattern in test_cp1.py test_task.py test_ik.py test_metrics.py test_cp2.py 'test_phase2*.py'; do
    "$python" -m unittest discover -s tests -p "$pattern" -v 2>&1 | tee -a "$pub/cp2/tests.log"
done
if grep -q 'skipped=' "$pub/cp2/tests.log"; then
    echo "Incomplete test run. Check the robot and CAD assets." >&2
    exit 1
fi
"$python" -m tools.phase2_cp1 --out "$raw/cp1" --publish "$pub/cp1"
"$python" -m tools.phase2_cp2 --out "$raw/cp2" --publish "$pub/cp2" --workers 8
"$python" -m tools.phase2_contact_audit --workers 8 \
    --comparison "$pub/cp2/comparison.json" --out "$pub/cp2/contact_audit.json"
"$python" -m tools.phase2_visibility --out "$pub/cp2/visibility"
"$python" -m tools.phase2_rank --root "$pub/cp2"
for trial in case_01 fine_y miss_x; do
    "$python" -m telepix.phase2.video solar_pcb "$trial" --source "$raw/cp2" --dest "$pub/cp2"
done
for trial in case_01 case_07; do
    "$python" -m telepix.phase2.video inhibit_pin "$trial" --source "$raw/cp2" --dest "$pub/cp2"
done
echo "Results    $pub"
