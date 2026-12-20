#!/usr/bin/env bash
# Isolated smoke test. Uses one training position and never updates a policy.
set -euo pipefail
cd "$(dirname "$0")/.."
sim=.venv/bin/python
act=.venv-act/bin/python
mode=${1:-physics}
case "$mode" in
    physics) export MUJOCO_GL=disable ;;
    rgb|act) export MUJOCO_GL="${MUJOCO_GL:-egl}" ;;
    *) echo "Usage: bash tools/verify_submission.sh [physics|rgb|act]" >&2; exit 2 ;;
esac
if [[ ! -x "$sim" || ! -f assets/a0912_2f85.xml || ! -f assets/vendor/oresat/solar_pcb.obj ||
      ( "$mode" == act && ! -x "$act" ) ]]; then
    echo "Prepare the environments and assets in docs/SUBMISSION_SETUP.md first." >&2
    exit 1
fi

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p outputs
run=$(mktemp -d outputs/verify-XXXXXXXX)
echo "Verification directory    $run"
"$sim" -m unittest discover -s tests -p test_cp1.py
"$sim" -m unittest discover -s tests -p test_phase2_cad.py
"$sim" - "$run" "$mode" <<'PY'
from pathlib import Path
import sys

import numpy as np

from telepix.cp3_raw import CAMS, SHAPE, check, digest
from telepix.phase2 import placements, recorder, replay
from telepix.phase2.submission import bank

root, mode = Path(sys.argv[1]), sys.argv[2]
train = bank("train2")
pilot = train[0]
result = recorder.collect(root, recorder.metadata(pilot), render=mode != "physics")
name = result["id"]
replay.replay(root, name)
check(result["success"] and result["limiter"]["limited"] == 0, f"Expert failed: {result}")
print(f"IK + replay    {name}    strict    {result['elapsed_ms']} ms    "
      f"max error {result['max_verify_error_mm']:.6f} mm")
if mode != "physics":
    for cam in CAMS:
        frames = np.load(root / "raw" / name / (cam + ".npy"), mmap_mode="r")
        check(frames.shape == (result["limiter"]["commands"], *SHAPE)
              and frames.dtype == np.uint8 and np.any(frames[0] != frames[-1]),
              f"Invalid or static camera: {cam}")
        print(cam, frames.shape)
if mode == "act":
    # Use an isolated train-only index for this smoke run.
    path = root / "splits/train.json"
    placements.freeze(path, train)
    placements.freeze(path.with_name("manifest.json"),
                      dict(seed=placements.SEED, files={path.stem: digest(path)}))
    placements.freeze(root / "index/pilot1.json", [name])
PY

if [[ "$mode" == act ]]; then
    export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HOME="$PWD/$run/hf"
    "$act" -m telepix.phase2.dataset "$run" pilot1 --device cpu
    "$sim" -m telepix.phase2.collect pilot1 --root "$run" --physics --jobs 1
    "$act" -m telepix.phase2.train "$run" pilot1 --check-only --device cpu
fi
echo "PASS    $mode    $run"
