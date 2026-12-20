# Phase 2 CP1·CP2 재현 방법

저장소 루트에서 Bash로 실행한다. 기준 환경은 Ubuntu 24.04 ARM64, Python 3.12.3, MuJoCo 3.3.0이다. 한글 이미지와 동영상에는 `fonts-noto-cjk`의 Regular와 Bold 글꼴, 헤드리스 렌더링에는 EGL이 필요하다.

기존 `.venv`, 로봇 XML과 OreSat 메시 일곱 개가 준비되어 있으면 [재검증 스크립트](../tools/verify_phase2.sh)를 바로 실행한다.

```bash
bash tools/verify_phase2.sh
```

실행마다 `outputs/phase2/recheck-XXXXXXXX/`에 새 디렉터리를 만들고 그 안의 `outputs/`에 원본 기록, `results/`에 테스트 로그와 비교 자료를 저장한다. 이 경로를 쓰면 이번에 측정한 기준 결과가 유지된다. 스크립트는 준비된 자산을 읽고 2~5절의 검증 작업을 수행한다. 모든 절차에서 Phase 1의 학습 데이터, 가중치, `.venv-act`는 사용하지 않는다.

## 1. 처음 설치할 때

로봇 XML과 연결된 원본 파일이 준비된 작업 공간에서는 아래 로봇 설치 블록을 건너뛴다. 새 작업 공간에서만 [Phase 1 모델](../assets/NOTICE.md)을 준비한다. CP1과 CP2는 `assets/a0912_2f85.xml`을 메모리로 읽는다. 핀 작업용 `assets/cp2.xml`은 이미 있으면 해시 검사만 수행한다.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python tools/fetch_assets.py
.venv/bin/python -m telepix.build
```

CAD 변환은 전용 환경을 둔다. [변환 의존성](../requirements-cad.txt)과 [도면 근거](PHASE2_CAD_EVIDENCE.md)를 확인할 수 있다. 변환 도구는 원본 캐시와 `outputs/oresat-study/`를 우선 확인하며, 없는 파일은 고정된 OreSat 커밋에서 내려받는다. 처음 설치할 때는 패키지와 원본을 받을 인터넷 연결이 필요할 수 있다.

```bash
python3.12 -m venv outputs/phase2/cad-env
outputs/phase2/cad-env/bin/python -m pip install -r requirements-cad.txt
outputs/phase2/cad-env/bin/python -m tools.phase2_cad
```

모든 원본을 이미 받았다면 마지막 명령에 `--offline`을 붙일 수 있다. 변환 시 원본 Git blob, 치수, 체적과 좌표축을 확인하고 `assets/vendor/oresat/`의 OBJ, [부품 명세](../assets/oresat/parts.json)와 [클램프 명세](../assets/oresat/inhibit_clamp.json)를 다시 생성한다. 파일을 바꿨다면 CP1과 CP2 검사를 모두 다시 실행해 측정값의 출처를 맞춘다.

## 2. 기준 실행과 같은 경로에서 테스트하기

**아래 2~5절은 기존 Phase 2 결과 파일을 같은 이름으로 갱신한다.** 보관된 결과와 재실행 결과를 나란히 비교하려면 위의 재검증 스크립트를 사용한다. 아래 명령은 한 셸에서 순서대로 실행한다.

```bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
mkdir -p results/phase2/cp2
for pattern in test_cp1.py test_task.py test_ik.py test_metrics.py test_cp2.py 'test_phase2*.py'; do
    .venv/bin/python -m unittest discover -s tests -p "$pattern" -v
done 2>&1 | tee results/phase2/cp2/tests.log
```

[기준 테스트 로그](../results/phase2/cp2/tests.log)에는 6회 실행, 총 58건 통과가 기록돼 있다. CAD 파일이 없으면 일부 테스트가 건너뛰어지므로 각 묶음의 실행 수와 `skipped` 표시도 확인한다.

| 패턴 | 검사 대상 | 통과 수 |
|---|---|---:|
| `test_cp1.py` | Phase 1 로봇과 구동기 | 8 |
| `test_task.py` | 핀과 소켓 장면 | 5 |
| `test_ik.py` | 역기구학, 경로와 제어 | 7 |
| `test_metrics.py` | 접촉과 안착 판정 | 9 |
| `test_cp2.py` | 핀 삽입과 실패 대조 | 4 |
| `test_phase2*.py` | CAD 6건, 비교 환경 9건, 조립 시험 10건 | 25 |

## 3. CP1 비교 및 CP2 물리 시험

```bash
.venv/bin/python -m tools.phase2_cp1 --publish results/phase2/cp1
.venv/bin/python -m tools.phase2_cp2 --workers 8 --publish results/phase2/cp2
```

CP1은 [후보 5종과 참조 프레임](../results/phase2/cp1/README.md)을 비교한다. CP2는 기판과 핀에 대해 각각 개발 배치 10곳에서 한 번씩 실행한다. 초기 XY는 제어기에 주어진다. 파지 명령과 위치 오차, 질량, 레일 높이 등의 대조 시험 16건은 점수에서 제외한다. 총 36쌍의 JSON과 NPZ 기록은 `outputs/phase2/cp2/<부품 ID>/`에, [집계 파일](../results/phase2/cp2/comparison.json)은 원본 및 결과 디렉터리에 저장된다.

## 4. 접촉 재검사, 시야 분석과 종합 점수

```bash
.venv/bin/python -m tools.phase2_contact_audit --workers 8
.venv/bin/python -m tools.phase2_visibility
.venv/bin/python -m tools.phase2_rank
```

- [접촉 재검사](../results/phase2/cp2/contact_audit.json)는 집계 파일에 기록된 입력과 모델 해시를 대조하고 1 kHz로 재실행한다. 두 후보의 `replay_matches`가 참이어야 한다. 재실행은 성공률의 분모에 추가하지 않는다.
- [카메라 검사](../results/phase2/cp2/visibility/README.md)는 320 × 240 영상 30장과 로봇을 화면에서 숨긴 대조군으로 부품의 가시 면적을 측정한다.
- [점수표](../results/phase2/cp2/ranking.csv)는 CP1의 부품별 기록, CP2의 집계 파일과 카메라 측정 파일을 함께 읽는다. [채점 코드](../tools/phase2_rank.py)의 공학적 판단과 개발 배치 성공 횟수로 계산한 점수를 [세부 결과](../results/phase2/cp2/ranking.json)에 기록한다. 이 점수로 ACT의 성공률을 예측하지 않는다.

## 5. 영상 5개 재생성

```bash
.venv/bin/python -m telepix.phase2.video solar_pcb case_01
.venv/bin/python -m telepix.phase2.video solar_pcb fine_y
.venv/bin/python -m telepix.phase2.video solar_pcb miss_x
.venv/bin/python -m telepix.phase2.video inhibit_pin case_01
.venv/bin/python -m telepix.phase2.video inhibit_pin case_07
```

렌더러는 3절에서 생성한 같은 이름의 JSON과 NPZ에서 자세를 읽는다. 영상은 1440 × 810, 20 fps이며 판정 화면을 약 2초간 유지한다. 정지 화면만 확인하려면 해당 명령에 `--preview`를 추가한다.

| 부품 | 개발 배치 | 대조 시험 |
|---|---|---|
| 태양광 기판 | [01](../results/phase2/cp2/solar_pcb/case_01.mp4) | [Y 방향 0.1 mm 오차](../results/phase2/cp2/solar_pcb/fine_y.mp4) · [X 방향 1.5 mm 오차](../results/phase2/cp2/solar_pcb/miss_x.mp4) |
| 스위치 핀 | [01](../results/phase2/cp2/inhibit_pin/case_01.mp4) · [07](../results/phase2/cp2/inhibit_pin/case_07.mp4) | 별도 영상 없음 |

다른 시스템에서 결과를 대조할 때는 모델과 CAD 해시, 시험별 종료 단계와 사유, 정렬 오차, 접촉 깊이를 우선 확인한다. 영상 압축이나 폰트 렌더링에 따라 이미지 파일의 바이트는 달라질 수 있다.

## 6. 한국어 결과 PDF

[6쪽 보고서](../results/phase2/cp2/OreSat-CP2-ko.pdf)는 위 모든 결과와 시스템 Python의 PyGObject, Cairo, Pango 및 Noto Sans CJK 글꼴을 사용한다. 프로젝트 루트에서 다음 명령으로 생성한다.

```bash
/usr/bin/python3 tools/phase2_brief.py
```

독립 재현 경로를 사용한 경우 마지막 인자에 해당 폴더의 `results/cp2` 경로를 전달한다. 보고서 해설은 이 실험의 해석에 맞춰 작성했다. 수치가 달라지면 해설, 합계와 대조 결과를 다시 검토해야 한다.
