# OreSat 태양광 기판 조립 재현 안내

[제출 요약](../README.md) · [작업과 판정 기준](PHASE2_TASK_DEFINITION.md) · [제출 가중치](../weights/README.md) · [실험 비교](../results/phase2/exp45_report.md)

| 확인할 내용 | 필요한 절 | 실행 결과 |
|---|---|---|
| CPU에서 로봇과 CAD, IK 전문가 검증 | 1 | 기판 안착과 저장 명령 재생 |
| 제출한 Base 300K 정책의 자율 실행 | 1·2 | 학습 위치 두 곳의 판정표와 물리 재생 결과 |
| 시연 수집 및 초기 정책 학습 | 1부터 3까지 | 새 학습 데이터와 200K 체크포인트 |
| 복구 실험과 최종 모델의 학습 이력 | 4 | 원본 실험에 필요한 입력과 공개 기록의 범위 |

저장소 루트에서 Bash로 실행한다. 기준 환경은 Ubuntu 24.04 ARM64, Python 3.12.3, MuJoCo 3.3.0이다. 실험은 시뮬레이터에서 수행했다. 1·2절은 모델을 학습하거나 기존 평가 결과를 변경하지 않는다.

## 1. 로봇과 기판을 준비하고 CPU에서 검증하기

Python 3.12와 `venv`, 시스템 OpenGL 라이브러리가 필요하다. Ubuntu의 관련 패키지는 `python3.12-venv`, `libgl1`, `libopengl0`, `libxrender1`이다. 최초 설치 시 Python 패키지와 `raw.githubusercontent.com`에 있는 원본을 받는다. CAD 변환용 환경은 시뮬레이션 환경과 분리한다.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python tools/fetch_assets.py
.venv/bin/python -m telepix.build

python3.12 -m venv outputs/cad-env
outputs/cad-env/bin/python -m pip install -r requirements-cad.txt
outputs/cad-env/bin/python -m tools.phase2_cad

bash tools/verify_submission.sh
```

- [로봇 원본과 라이선스](../assets/NOTICE.md)에는 Doosan Robotics A0912 URDF와 MuJoCo Menagerie Robotiq 2F-85 MJCF의 커밋이 기록돼 있다. 다운로드 후 `assets/a0912_2f85.xml`에 관절 14개, 구동기 7개, 메시 36개가 생성된다.
- [OreSat 원본과 변환 내역](../assets/oresat/README.md)에는 보관된 기계 설계 7종의 파일 경로와 치수가 있다. 태양광 기판은 DXF 외곽선을 1.6 mm 두께로 돌출해 만들고 Y 프레임은 STEP에서 변환한다. 변환기는 원본 Git 블롭을 검증하고 `assets/oresat/`의 명세 JSON 두 개를 다시 쓴다. 원본 캐시가 모두 있으면 `outputs/cad-env/bin/python -m tools.phase2_cad --offline`으로 작업할 수 있다.
- [검증 스크립트](../tools/verify_submission.sh)는 로봇 8건과 CAD 6건을 검사하고 학습 위치 `train_12_00`에서 초기 위치를 아는 IK 전문가의 명령을 기록한 뒤 새 시뮬레이터에서 재생한다. 매회 `outputs/verify-XXXXXXXX/`에 독립적으로 기록한다. 기준 실행에서 13.50초에 완료했고 후퇴 후 구멍 8개의 최대 평면 오차는 **0.018141 mm**였다. 이 값은 전문가의 정렬 오차다.

## 2. 제출 모델을 복원하고 두 위치에서 실행하기

기준 ACT 환경은 LeRobot 0.7.1, PyTorch 2.12.1+cu130, torchvision 0.27.1이다. [설치 목록](../requirements-act.txt)은 이 Linux 환경의 CUDA 패키지도 포함한다. 검증 장비에서 세 가상환경의 설치 용량은 합계 약 6.8 GiB였다. 시스템별 휠 제공 여부에 따라 설치가 달라질 수 있다.

```bash
python3.12 -m venv .venv-act
.venv-act/bin/python -m pip install -r requirements-act.txt
.venv-act/bin/python -m pip check
python3 tools/restore_policy.py
```

[복원 도구](../tools/restore_policy.py)는 [조각 5개와 전체 파일의 크기 및 SHA-256](../weights/MANIFEST.json)을 확인한다. 복원한 `outputs/phase2/submission/policy.pt`에는 가중치, 정규화 통계, 추론 조건 `exec1_all_exp`가 들어 있다. 50 ms마다 외부·손목 RGB와 실측 관절각 6개, 그리퍼 내폭을 입력하고 같은 시각에 해당하는 팔·그리퍼 예측을 지수 가중 평균한다.

렌더링에는 EGL이 필요하다. Ubuntu에서 `libegl1`과 장치에 맞는 그래픽 드라이버를 사용한다. GPU를 쓰지 않을 경우 아래 **Mesa 소프트웨어 렌더링** 설정을 먼저 적용한다. 추론 장치와 영상 렌더링 장치는 별도로 결정된다.

```bash
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
bash tools/verify_submission.sh act

.venv-act/bin/python -m telepix.phase2.submission run \
  --checkpoint outputs/phase2/submission/policy.pt --split train2 \
  --output-root outputs/recheck/runs --results-root outputs/recheck/reports
```

- `act` 검사는 1절의 시연을 두 카메라로 촬영한다. 각 270장 중 초기 정착 6장을 제외한 264개 행동과 영상 528장을 LeRobot v3로 변환하고 복원한다. CPU에서 ACT의 입력·출력과 기울기를 검사한다. 기준 결과는 역변환 명령의 물리 재생 최대 오차 **0.018152 mm**, `optimizer_steps = 0`이다. 카메라까지만 확인하려면 `bash tools/verify_submission.sh rgb`를 사용한다.
- 이어지는 [제출 정책 실행](../telepix/phase2/submission.py)은 두 학습 위치에서 정책이 처음부터 끝까지 제어한다. `outputs/recheck/reports/train2/trials.csv`에서 위치별 판정, `metrics.json`에서 성공 건수와 명령 재생 일치를 확인한다. **재생 일치**는 저장한 명령으로 같은 물리 결과를 얻었다는 뜻이다. 조립 성공은 `successes`로 확인한다. 두 위치는 최종 시험 집계에서 제외한다.
- 같은 출력 폴더로 재시작하면 완료된 기록을 검증해 재사용한다. 처음부터 재측정하려면 두 출력 경로를 모두 새 경로로 바꾼다. [전체 평가 방법](../weights/README.md)과 [렌더링 반복 검사](../results/phase2/exp4/README.md)를 참고한다. 동일한 가중치에서도 새 영상의 픽셀 차이가 누적되면 종료 시점과 사유가 달라질 수 있다.

<details>
<summary>Mesa 소프트웨어 렌더링으로 CPU에서 실행하기</summary>

Ubuntu에서 `libegl-mesa0`, `libgl1-mesa-dri`와 Mesa의 EGL 소프트웨어 장치가 있는 경우에 사용한다. 별도 셸에서 다음 블록을 실행한 뒤 같은 셸에서 2절의 검증 및 추론 명령을 실행한다. 메인 실험에는 GPU를 사용했다. 소프트웨어 렌더러는 처리 시간과 영상이 달라질 수 있다.

```bash
export MUJOCO_GL=egl CUDA_VISIBLE_DEVICES="" LP_NUM_THREADS=2
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
device=$(.venv/bin/python - <<'PY'
from mujoco.egl import egl_ext as egl
from OpenGL.EGL.EXT.device_query import eglQueryDeviceStringEXT
for i, device in enumerate(egl.eglQueryDevicesEXT()):
    if b"EGL_MESA_device_software" in eglQueryDeviceStringEXT(device, egl.EGL_EXTENSIONS):
        print(i)
        break
else:
    raise SystemExit("Mesa software EGL unavailable")
PY
)
export MUJOCO_EGL_DEVICE_ID="$device"
```

기준 장비에서 Mesa llvmpipe와 CPU 추론으로 점검한 `train2` 결과는 **명령 재생 일치 2/2, 조립 성공 0/2**였다. 한 번은 이송 중 양쪽 패드의 하중이 유지되지 않았고, 한 번은 양쪽 접촉 100 ms를 채우기 전에 기판이 들렸다. 사용 가능한 소프트웨어 장치가 없으면 1절의 물리 시험은 EGL 없이 실행할 수 있다.

</details>

## 3. 선택 사항 · CP3 시연부터 CP4 200K까지 새로 학습하기

이 절의 명령은 장시간 실행된다. **새 작업 사본에서 실행**하면 기존 실험과 분리할 수 있다. CUDA 장치를 사용할 수 있는 새 셸과 EGL, 한글 영상을 위한 `fonts-noto-cjk`가 필요하다. 기존 CP3·CP4 로컬 산출물이 차지한 디스크 공간은 각각 약 8.7 GiB, 48 GiB였다.

```bash
(
set -e
.venv-act/bin/python -c 'import torch; assert torch.cuda.is_available()'
export PHASE2_CP3_RESULTS="$PWD/outputs/phase2/cp3/reports"
CP3_JOBS=4 bash tools/run_phase2_cp3.sh all
CP3_JOBS=4 bash tools/run_phase2_cp3.sh verify
bash tools/run_phase2_200k.sh train
bash tools/run_phase2_200k.sh eval
)
```

1. [CP3 수집기](../tools/run_phase2_cp3.sh)는 [CP2 대조 기록](../results/phase2/cp2/comparison.json)을 확인하고 `outputs/phase2/cp3/v1/`에 새 시연과 분할을 생성한다. `pilot1 ⊂ train10 ⊂ train50`이므로 정상 전문가 시연은 50건, 13,200행이다. 개발용 교정 4건은 학습에서 제외한다. [기준 검증 결과](PHASE2_CP3_RESULTS.md)와 대조할 수 있다.
2. [CP4 학습 계획](../telepix/phase2/overnight.py)은 배치 16으로 세 부분집합에 각각 40, 38, 234 에폭을 적용한다. 옵티마이저 갱신 횟수는 680 + 6,270 + 193,050 = 200,000이다. 단계 전환 때 가중치, 정규화 통계, 옵티마이저와 난수 상태를 이어받는다.
3. 다른 셸의 `bash tools/run_phase2_200k.sh status`에서 진행률을 확인한다. 학습 로그와 단계별 평가 결과는 `outputs/phase2/cp4/act200k/` 아래 `train.log`, `eval.log`, `evaluation.json`에 남는다. 마지막 200K 저장본은 `train50/epoch_234.pt`다. `eval`은 학습·검증 위치만 사용한다.

## 4. 후속 실험의 원본 의존성

**제출 가중치로 추론하는 데 원본 학습 기록은 필요하지 않다.** 저장소에는 분석 코드, 공개 결과와 제출 추론본을 담았다. 대용량 `outputs/`의 원본 RGB·궤적, 학습 재개용 체크포인트와 옵티마이저 상태는 포함하지 않았다. 이전 설계 문서의 `outputs/` 링크는 당시 로컬 기록 경로다.

| 실험 | 필요한 원본과 수행 내용 | 공개 기록 |
|---|---|---|
| CP5 | [원본 검사](../telepix/phase2/cp5_sources.py)에서 CP3 정상 시연과 CP4 200K 모델의 학습 위치 실패 50건을 연결한다. 상태를 복원한 뒤 IK 전문가가 교정한다. | [실패 복구](../results/phase2/cp5/README.md) · [Recovery A-v2](../results/phase2/cp5/a_v2/README.md) |
| CP6 | [실행기](../tools/run_phase2_cp6.sh)는 원본 200K 모델과 CP5 검증 자료를 확인한다. 정상 시연을 쓰는 Base와 5%를 교정 표본으로 바꾼 Recovery에 각각 100K를 추가한다. | [학습과 평가 조건](../results/phase2/cp6/README.md) |
| 실험 4 | [추론 비교](../tools/phase2_exp4_eval.py)는 CP6 Base 300K와 대응하는 원본 평가 기록에서 5가지 제어 조건을 비교한다. 제출 조건은 `exec1_all_exp`다. | [위치별 비교](../results/phase2/exp4/README.md) |
| 실험 5 | [재구성 실험](../tools/run_phase2_exp5.sh)은 200K에서 출발해 교정 후 하강·상승 구간을 포함하도록 표본을 재편하고 50K를 추가한다. | [체크포인트별 기록](../results/phase2/exp5/evaluation.json) |

이 실험들은 당시 원본의 해시, 판정 분포와 교정 구간을 고정했다. 3절에서 새로 학습한 200K 모델은 원본과 해시나 실패 위치가 달라질 수 있으므로 후속 실험의 원본 검사를 통과한다고 보장할 수 없다. 새로운 실패 기록을 사용하려면 해당 모델의 복구 후보를 다시 선정하고 별도 실험으로 검증해야 한다.

## 5. 제출 기록 검산과 결과물 생성

- `python3 tools/check_submission.py`는 Python 표준 라이브러리로 CP3에서 확정한 좌표 목록의 해시와 집합 간 거리, CSV 해시와 단계 순서, 검증 때 선택한 조건과 평가 설정을 대조한다. [ACT 환경에서 실행한 자동 테스트 232건](../results/submission/tests.log)의 명령은 `.venv-act/bin/python -m unittest discover -s tests -v`다.
- [저장 명령 재생](../results/submission/replay/README.md)은 1절의 자산과 시뮬레이션 환경만 필요하다. `.venv/bin/python -m tools.replay_submission --all`은 100회의 물리 상태와 판정을 다시 계산한다. [검증 로그](../results/submission/replay/verified.log)에서 종료 시각을 볼 수 있다.
- [진단 표 생성기](../tools/submission_diagnostics.py)는 2절의 실행 명령에서 `--split test100`을 사용한 뒤 `.venv/bin/python tools/submission_diagnostics.py --raw outputs/recheck/runs/test100/raw --report outputs/recheck/reports/test100`으로 실행한다. 새로 생성한 원본의 해시를 해당 실행의 CSV와 검증한다. 시작 받침대 및 두 패드 하중의 연속 양수 구간, 종료 시 X 여유와 하중, 1초 유지 이후 목표 방향 진행률과 최소 XY 거리를 구한다. 음수 여유는 평행한 패드가 열린 채 하강할 때만 충돌 진단에 쓴다.
- PDF는 Ubuntu에서 `python3-cairo`, `python3-gi-cairo`, `gir1.2-gtk-3.0`, `fonts-noto-cjk` 준비 후 `/usr/bin/python3 tools/submission_pdf.py`로 다시 만들 수 있다. [제출 영상 제작 코드](../tools/phase2_submission_video.py)는 전문가·검증·최종 시험의 원본 로그를 사용한다. 전체 원본 영상을 배포하지 않으므로 [완성된 MP4](../results/submission/assembly.mp4?raw=true)를 제공한다.
