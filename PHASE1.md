# TelePIX · 핀 삽입 실험 기록

[최종 과제인 OreSat 기판 조립으로 돌아가기](README.md)

## Phase 1 · 핀 삽입 실험

MuJoCo에서 두산 A0912와 Robotiq 2F-85가 세워진 핀을 집어 고정 소켓에 끼우는 조립 과제다. **CP4의 학습기와 자율 실행기를 구현했다.** 전문가는 시뮬레이터가 제공하는 핀 좌표로 역기구학(IK) 경로를 계산한다. ACT는 외부와 손목 영상, 실측 관절각과 패드 간격만 관측한다.

[성공 영상](results/cp2/case_01.mp4) · [그리퍼 개방 대조 영상](results/cp2/open_gripper/case_01.mp4) · [배치별 검증 보고서](docs/CP2_RESULTS.md) · [제어 설계](docs/CP2.md) · [전체 과제 설계](DESIGN.md)

[![CP2 핀 삽입 시연과 외부·손목 카메라](results/cp2/case_01.png)](results/cp2/case_01.mp4)

## 환경 준비

저장소 루트에서 실행한다. Ubuntu 24.04 ARM64, Python 3.12.3, NVIDIA GB10에서 확인했다. 원본 에셋이 없는 경우 첫 다운로드에 GitHub 연결이 필요하다. 작업 공간에 `.venv`와 `assets/a0912_2f85.xml`, `assets/vendor/`가 준비되어 있으면 검증부터 실행한다.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python tools/fetch_assets.py
.venv/bin/python -m telepix.build
.venv/bin/python -m telepix.task
```

[원본 에셋](assets/NOTICE.md)은 커밋을 고정하고 이미 받은 파일을 재사용한다. 생성된 두 XML은 `assets/vendor/`의 메시를 상대 경로로 참조한다. `telepix.task`는 외부 뷰어용 `assets/cp2.xml`을 내보낸다. CP2 실행 시에는 CP1 XML에서 작업 장면을 메모리에 직접 구성한다.

## CP4 · ACT 학습과 자율 조립

[CP1~4 재검증 결과와 실행 방법](docs/CP4_RESULTS.md) · [실험 설계](docs/CP4.md) · [학습기](telepix/train_act.py) · [자율 실행기](telepix/rollout_act.py) · [자동 테스트](results/cp4/tests.log)

제어기에서 전문가 명령을 재생해 100/100 성공했고, GPU 학습을 중단·재개한 결과가 연속 실행과 일치했다. 학습용 10개 시연으로 1 epoch만 갱신한 ACT의 자율 조립은 0/10이었다. 정식 소량 학습과 본학습은 남아 있다. 검증 50곳과 최종 평가 100곳은 이번 재검증에 사용하지 않았다.

아래 CP3 환경과 로컬 데이터가 준비된 상태에서 다음 명령으로 자동 테스트를 실행할 수 있다. 학습, 저장, 재개와 실제 MuJoCo 실행 명령은 [실행 예시](docs/CP4_RESULTS.md)에 있다.

```bash
MUJOCO_GL=egl .venv-act/bin/python -m unittest discover -s tests -v
```

## CP3 · 전문가 시연과 학습용 데이터

[결과 및 검증 기록](docs/CP3_RESULTS.md) · [수집 설계](docs/CP3.md) · [시연 영상](results/cp3/demo.mp4) · [위치 분포](results/cp3/coverage.png) · [측정값](results/cp3/summary.json)

개발 위치 50곳, 별도의 학습 위치 100곳에서 전문가가 각 1회 조립했다. 모든 시연이 물리 검사를 통과했다. 학습용 LeRobot v3 데이터는 `outputs/cp3/v1/train100`에 있고, 같은 목록의 첫 10건으로 만든 `train10`도 있다. 두 데이터셋을 합치면 10건이 중복된다. 정책 학습은 CP4에서 시작한다.

[![세 배치에서 같은 시점에 본 외부·손목 영상](results/cp3/demo.png)](results/cp3/demo.mp4)

### 설치와 재현

위의 환경 준비를 먼저 실행한다. 시뮬레이션용 PyAV 16과 LeRobot용 PyAV 15는 별도 가상환경에 설치한다. [학습 의존성 목록](requirements-act.txt)은 Ubuntu 24.04, Linux ARM64, Python 3.12.3에서 사용한 버전이다. NVIDIA GB10에서 CUDA 13.0을 확인했다.

```bash
python3 -m venv .venv-act
.venv-act/bin/python -m pip install -r requirements-act.txt
.venv-act/bin/python -m pip check
.venv-act/bin/python -m unittest discover -s tests -v
```

이미 생성된 데이터가 있으면 아래 명령으로 실제 ACT 순전파·역전파, 행동 마스크와 추론을 확인한다. 옵티마이저는 실행하지 않는다. 데이터 ZIP을 다른 경로에 풀었다면 첫 인자를 해당 `train10` 또는 `train100` 경로로 바꾼다.

```bash
OMP_NUM_THREADS=4 .venv-act/bin/python -m telepix.act_smoke outputs/cp3/v1/train10 --out outputs/check10.json
OMP_NUM_THREADS=4 .venv-act/bin/python -m telepix.act_smoke outputs/cp3/v1/train100 --out outputs/check100.json
```

### 처음부터 수집하기

저장소 루트에서 아래 명령을 실행한다. 무압축 원본이 약 18 GiB다. 변환·임시 파일까지 고려해 여유 공간을 확보한다. `CP3_JOBS`는 병렬 물리 실행 수이며 기본값은 4다. 실행 예시는 기존 결과와 분리한 `outputs/reproduce`에 저장한다.

```bash
CP3_BASE=outputs/reproduce CP3_JOBS=10 bash tools/run_cp3.sh all
```

- `all`은 `pilot → splits → dev → train10 → train100 → report` 순서다. 각 이름으로 단계별 실행도 가능하다. 단계 간에는 같은 `CP3_BASE`를 쓴다. 기본값은 `outputs/cp3`다.
- `pilot`은 기존 CP2 기록 한 건을 변환한다. `splits`는 좌표를 고정하고 300 ms의 초기화만 검사한다. `dev`는 지정한 50곳을 각각 한 번 시도한다. 검증 50곳과 최종 평가 100곳에서는 조립을 실행하지 않는다.
- `train10`, `train100`은 원본 수집부터 LeRobot 저장·재로딩, 명령 재실행, ACT 연결 검사를 진행한다. `report`는 `v1/reports/summary/`에 결과표, 위치 분포, 비교 영상을 쓴다. 데이터와 모델은 외부 서비스에 올리지 않는다.
- 원본 물리 기록이 저장된 뒤 렌더링이 중단되면 같은 단계에서 해당 명령을 재사용한다. 파일이 깨졌거나 시뮬레이터 설정이 바뀌면 중단한다. 원본 기록까지 잃었다면 기존 시도 이력을 보존하고 새 출력 경로로 다시 시작한다.
- 설계 단계의 CP2 분석은 `MUJOCO_GL=egl .venv/bin/python -m tools.cp3_preflight`로 재현한다. [사전 시험](results/cp3_preflight.json)과 신규 수집 결과를 구분한다.

## CP2 · 핀 파지와 삽입

```bash
# 지정한 10개 배치, 그리퍼를 열어 둔 대조 시험, 회귀 검사
.venv/bin/python -m telepix.validate_cp2
.venv/bin/python -m telepix.validate_cp2 --open-gripper
.venv/bin/python -m unittest discover -s tests -v

# 기준 위치 한 건을 처음부터 실행하고 시연 영상 저장
MUJOCO_GL=egl .venv/bin/python -m telepix.validate_cp2 --case 1 --videos

# 위 10개 배치의 명령으로 물리를 다시 계산하고 카메라 점검
MUJOCO_GL=egl .venv/bin/python -m telepix.replay_cp2 outputs/cp2 --rgb
```

기본 검증은 화면 없이 실행된다. [기준 결과](results/cp2/summary.json)와 별개로 `outputs/cp2/`에 배치별 JSON과 NPZ를 저장한다. 한 건만 실행할 때는 `--case 1`부터 `--case 10`까지 선택할 수 있다. 위 단일 실행 영상은 `outputs/cp2_case_01/case_01.mp4`에 저장된다. 개방 대조 결과는 `outputs/cp2_open/`에 남고 예상한 `grasp_failed`가 발생해야 검사가 통과한다.

## CP1 · 로봇 통합과 무부하 검증

18초 동안 각 관절을 하나씩 움직여 원위치로 돌린 뒤 그리퍼를 닫고 다시 연다.

[18초 검증 영상](results/cp1.mp4) · [측정 결과 JSON](results/checks.json) · [CP1 재검증 보고서](docs/CP1_VERIFICATION.md) · [CP2 사전 실험](results/cp2_preflight.json)

[![전체 로봇과 그리퍼 확대 화면, 여섯 관절의 목표각과 측정각, TCP 좌표](results/cp1.png)](results/cp1.mp4)

```bash
.venv/bin/python -m telepix.validate
```

검증에 실패하면 0이 아닌 종료 코드를 반환하고, 통과하면 `outputs/checks.json`에 결과를 쓴다.

### 창에서 반복 재생

```bash
.venv/bin/python -m telepix.demo
```

그래픽 세션에서 왼쪽 드래그로 회전하고 휠로 확대한다. 스페이스바로 일시 정지와 재개를 전환하고 Esc로 종료한다. Python 데모는 MJCF의 `home` 키프레임에서 시작해 매 물리 스텝에 목표 명령을 보낸다. XML만 외부 뷰어에 열면 이 동작 시퀀스는 재생되지 않는다.

### 창 없이 MP4 저장

```bash
MUJOCO_GL=egl .venv/bin/python -m telepix.demo --video outputs/cp1.mp4
```

EGL 렌더링을 사용한다. PyAV로 1600×900, 30 fps H.264 영상과 같은 이름의 PNG 미리보기를 저장한다. 화면의 확대 카메라는 상태 확인용이다. 관절 값은 도 단위이며 TCP는 로봇 베이스 좌표계에서 측정한 mm 단위다.

### 무부하 검증 항목과 측정값

| 항목 | 판정 기준 | 이 환경에서의 결과 |
|---|---|---|
| 원본 URDF와 비교 | 6축의 관절 범위·구동기 범위·토크 한계 일치, 18개 자세에서 플랜지와 TCP 오차 1 mm 및 0.5° 이내 | 위치 오차 10⁻⁹ mm 미만, 방향 오차 0.000003° 미만 |
| 장착면 | 플랜지 끝면과 그리퍼 장착면이 기준면에서 각각 0.1 mm 이내 | 면 간 거리 0.00001 mm 미만 |
| 중력 아래 자세 유지 | 5초간 TCP 이동 1 mm 미만, 비정상 접촉 없음 | 최대 0.000163 mm |
| 각 축 왕복 | 추종 오차 0.5° 미만, 정지 오차 0.05° 미만, 원본 속도·토크 한계 내 동작 | 최대 0.182°, 정지 시 최대 0.00019° |
| 패드 개폐 | 열 때 85 ± 1 mm, 닫을 때 간격의 절댓값 0.2 mm 미만 | 85.121 → −0.059 → 85.121 mm |
| 충돌 | 정상 시연에서 양쪽 패드 외 접촉 없음, 별도 검사에서 팔·패드와 작업대 각각 충돌 검출 | 예상 밖 접촉 0건, 두 충돌 검사 통과 |

- `telepix/kinematics_check.py`는 URDF 원점과 관절축에서 순기구학을 독립적으로 계산한다. 18개 자세는 기구학 비교용이다. 무작위 자세나 의도적으로 작업대와 겹치는 검사 자세에는 물리 적분을 수행하지 않는다.
- `telepix/build.py`는 팔의 질량·관성·축·위치 및 토크 한계를 가져와 `link_6`에 Menagerie 모델을 결합한다. 색상과 카메라를 조정했고 그리퍼의 텐던, 링크 제약과 구동기 설정을 유지했다. 별도 어댑터 없이 장착면을 일치시킨 가정이다.
- `telepix/robot.py`는 1 ms 간격으로 위치 PD 제어와 속도·동역학 보상을 적용한다. 팔 명령은 rad, 닫힘 신호는 0~1이다. MuJoCo가 구동기 입력과 토크를 제한한다. 속도 한계는 이 시연에서 확인한 값이며 임의 명령에 대한 속도 제한 기능은 포함하지 않는다.
- 개방 폭은 패드 충돌 상자 4개를 닫힘 축에 투영한 최소 간격이다. 완전히 닫혔을 때의 작은 음수는 패드 기울기와 유연한 접촉 모델에서 생긴다. 실제 접촉점의 최대 관통 깊이는 0.031 mm였고 영상은 음수 폭을 0으로 표시한다.

### TCP와 패드 중심

명목 `tcp`의 방향은 `link_6`와 같고 원점은 로컬 +Z 방향으로 155.8 mm 떨어져 있다. 위치는 원본 `pinch`와 일치한다. 손가락이 회전하므로 실제 패드 중앙은 개방 폭에 따라 이동한다. `measure_jaws()`는 현재 간격과 양쪽 패드 안쪽 면의 평균 위치를 m 단위로 반환한다.

무부하 닫힘 명령 0.4745에서 2.5초 후 간격은 45.99 mm, 패드 중앙은 명목 TCP에서 손목 쪽으로 3.84 mm였다. CP2에서는 이 값을 파지 높이 계산에 사용하고 부하가 걸린 상태에서 양쪽 패드의 접촉력과 미끄러짐을 측정한다.
