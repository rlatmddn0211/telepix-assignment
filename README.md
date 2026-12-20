# OreSat 1U 태양광 기판 조립

**TelePIX Physical AI 펠로십 · 조립 AI**

두산 A0912에 Robotiq 2F-85를 장착하고 MuJoCo에서 태양광 기판을 집어 Y 프레임의 체결 구멍 8개에 맞춰 놓는 작업을 학습했다. 외부·손목 RGB와 관절 상태를 이용하는 ACT 정책을 평가했다.

[**결과 보고서**](REPORT.md) · [PDF 요약](results/submission/report.pdf) · [결과 영상 재생·다운로드](results/submission/assembly.mp4?raw=true) · [설치와 실행](docs/SUBMISSION_SETUP.md) · [가중치](weights/README.md) · [최종 시험 100회](results/submission/test100/trials.csv)

[![IK 전문가와 ACT의 동작 비교 영상 열기](results/submission/poster.jpg)](results/submission/assembly.mp4?raw=true)

## 최종 시험 결과

학습·검증에 쓰지 않은 초기 위치 100곳에서 한 번씩 자율 실행했다. **파지 54회, 50 mm 상승 후 1초 유지 및 이송 시작 36회, 정밀 조립 완료 0회**였다. 이송을 시작한 36회 모두 안착 전에 한쪽 패드의 하중이 사라졌다.

| 구분 | 시도 | 파지 | 1초 유지 | 이송 시작 | 안착 | 정밀 조립 |
|---|---:|---:|---:|---:|---:|---:|
| IK 전문가 시연 재생 · 학습 위치 | 50 | 50 | 50 | 50 | 50 | 50 |
| ACT · 모델 선택용 검증 | 20 | 10 | 9 | 9 | 0 | 0 |
| **ACT · 고정 모델 최종 시험** | **100** | **54** | **36** | **36** | **0** | **0** |

- **평가 조건**은 시작점의 X와 Y 각각 ±10 mm, 회전 및 목표 고정, 시도당 18초다. 기판을 놓고 30 mm 이상 후퇴한 뒤 1초간 구멍 8개 각각의 중심 오차가 0.05 mm 이내여야 한다. [전체 판정 규칙](docs/PHASE2_TASK_DEFINITION.md)
- **제출 정책**은 정상 시연으로 학습한 Base 300K다. 50 ms마다 관측하고 같은 시각을 예측한 팔·그리퍼 명령 전체를 지수 가중 평균한다. [다섯 가지 추론 방식과 복구 학습 비교](results/phase2/exp45_report.md)
- **영상**은 66.55초다. 00:04부터 IK 전문가 성공, 00:21부터 ACT 이송 중 하중 상실, 00:35부터 파지 확정 전 상승, 00:51부터 시험 위치의 충돌, 00:59부터 최종 집계를 볼 수 있다. 조립에 성공한 영상은 초기 좌표를 아는 전문가 시연이다.

## 실행 방법

Ubuntu 24.04 ARM64 · Python 3.12 · MuJoCo 3.3.0 · LeRobot 0.7.1 기준이다. 최초 설치에는 인터넷이 필요하다. 저장소를 복제한 뒤 루트에서 실행한다. [환경별 설치, CPU 렌더링, 학습과 재현 범위](docs/SUBMISSION_SETUP.md)

### 1. Python 표준 라이브러리로 결과 검산

```bash
git clone --depth 1 https://github.com/rlatmddn0211/telepix-assignment.git
cd telepix-assignment
python3 tools/check_submission.py
```

Python 표준 라이브러리로 [학습·검증·시험 좌표](results/submission/splits/)의 해시와 분리 여부, 제출 정책 설정, 검증 및 시험 CSV의 단계별 집계를 검사한다. [자동 테스트 232건](results/submission/tests.log) · [명령 재생 100건](results/submission/replay/verified.log) · [최종 집계 JSON](results/submission/test100/metrics.json) · [실패 진단 CSV](results/submission/test100/diagnostics.csv)

### 2. CPU에서 로봇·기판 생성과 물리 재생

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python tools/fetch_assets.py
.venv/bin/python -m telepix.build
python3.12 -m venv outputs/cad-env
outputs/cad-env/bin/python -m pip install -r requirements-cad.txt
outputs/cad-env/bin/python -m tools.phase2_cad

bash tools/verify_submission.sh
.venv/bin/python -m tools.replay_submission --trial test_04_01
```

첫 검증은 로봇과 CAD 검사 후 학습 위치 한 곳에서 IK 전문가 시연을 재현한다. 두 번째 명령은 영상에 나오는 ACT 충돌 사례를 저장한 명령으로 재생하고 원래 상태와 대조한다. `--trial test_04_01`을 `--all`로 바꾸면 100회 전체를 검사한다. [명령 재생 검증의 범위](results/submission/replay/README.md)

### 3. 제출 가중치로 ACT 자율 실행

2단계의 자산과 EGL 렌더링 환경이 필요하다. 저장소에 추론용 가중치를 5개로 나눠 포함했다. 아래는 재학습 없이 학습 위치 두 곳을 새로 렌더링하고 정책을 실행하는 명령이다.

```bash
python3.12 -m venv .venv-act
.venv-act/bin/python -m pip install -r requirements-act.txt
python3 tools/restore_policy.py
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv-act/bin/python -m telepix.phase2.submission run \
  --checkpoint outputs/phase2/submission/policy.pt --split train2 \
  --output-root outputs/recheck/runs --results-root outputs/recheck/reports
```

시험 전체를 다시 실행하려면 `--split test100`을 사용한다. 결과는 `outputs/recheck/reports/test100/`에 기록된다. 새로 렌더링한 영상의 작은 차이가 이후 동작에 누적될 수 있다. 저장 명령의 물리 재생 검증과 새 영상에 의한 자율 실행은 서로 다른 검사다. [가중치 무결성·실행 안내](weights/README.md)

## 코드와 실험 기록

| 확인할 내용 | 코드와 근거 |
|---|---|
| 로봇 결합 및 검증 | [URDF → MJCF](telepix/build.py) · [관절·개폐·충돌 확인](docs/CP1_VERIFICATION.md) · [원본과 라이선스](assets/NOTICE.md) |
| 기판과 프레임 | [CAD 원본과 치수](assets/oresat/README.md) · [물리 장면](telepix/phase2/bench.py) · [판정기](telepix/phase2/judge.py) |
| 전문가와 데이터 | [IK 경로](telepix/phase2/trial.py) · [에피소드 수집](telepix/phase2/recorder.py) · [LeRobot 변환 및 재생](docs/PHASE2_CP3_RESULTS.md) |
| 정책과 평가 | [학습](telepix/phase2/train.py) · [300K 연장](telepix/phase2/cp6_train.py) · [시간 앙상블](telepix/cp4_policy.py) · [최종 평가](telepix/phase2/submission.py) |
| 실패와 복구 | [200K 실패 영상 11편](results/phase2/cp4/review/README.md) · [복구 데이터](results/phase2/cp5/a_v2/README.md) · [실패 원인 분리 실험](results/phase2/cp6/diagnosis/README.md) · [재구성 후 50K](results/phase2/exp5/README.md) |
| 선행 실험 | [Phase 1 핀 삽입](PHASE1.md) · [Phase 2 후보 비교](docs/PHASE2_CP2_RESULTS.md) |

제출 과제는 **Phase 2의 기판 정렬과 안착**이다. 원시 영상 데이터셋과 학습 재개용 중간 체크포인트는 제외했다. 과거 단계에서 작성한 문서는 각 실험 당시의 상태를 담고 있다. 최종 판단과 실물 이식 고려 사항은 [결과 보고서](REPORT.md)에 정리했다.
