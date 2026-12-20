# OreSat 태양광 기판 조립용 ACT 가중치

**CP6 Base 300K · `exec1_all_exp`**를 제출용으로 고정했다. CP4에서 200,000회 갱신한 정책을 정상 전문가 시연 50건으로 100,000회 더 학습했다. [실험 4](../results/phase2/exp4/README.md)의 시간 앙상블은 추론 시 적용한다. 이 파일에는 모델 가중치와 실행에 필요한 통계, 설정이 들어 있다. 학습을 재개하는 데 쓰는 옵티마이저 상태와 난수 상태는 제외했다.

## 복원 및 무결성 확인

저장소 루트에서 Python 3.12로 실행한다. 복원 단계는 표준 라이브러리만 사용한다.

```bash
python3 tools/restore_policy.py
```

[복원 도구](../tools/restore_policy.py)는 [목록](MANIFEST.json)에 적힌 순서로 압축하지 않은 조각 5개를 읽고 각 조각과 전체 파일의 크기 및 SHA-256을 확인한다. 기본 경로는 `outputs/phase2/submission/policy.pt`다. 같은 파일이 있으면 검증하고, 다른 파일이 있으면 보존하고 중단한다. 다른 위치로 복원하려면 `--out`을 지정한다.

| 항목 | 값 |
|---|---|
| 복원 크기 | 206,433,275 bytes |
| 복원 파일 SHA-256 | `73e1f7c24e5f6c5cd8436561b997a61ff2028d35aff8274a4d941fa6fc20049a` |
| 원본 학습 파일 SHA-256 | `bc77671ff234f5040190507bc65d4587b62acee1a9f209c38ad3a97e9d9dd5e6` |
| 모델 텐서와 설정의 SHA-256 (`policy_sha256`) | `5bde4fb452302e542c45132ce560527a6f5d408fb0d8516a68c38485b0056ce4` |

## 입력과 제어

- 50 ms마다 외부·손목 RGB 영상 두 장(각 320×240)과 관절각 6개(rad), 패드 간격(m)을 입력한다. RGB는 255로 나눈다.
- `info.stats`에는 CP4의 첫 학습 시연인 `pilot1`에서 구한 상태와 행동의 축별 평균과 표준편차가 들어 있다. 후속 학습과 평가에서도 같은 값을 사용한다. 표준편차 하한은 `1e-6`이다.
- 한 번에 20개 시점의 목표 관절각과 그리퍼 닫힘 명령을 예측한다. [제어기](../telepix/cp4_policy.py)는 현재 시각을 가리키는 예측을 최대 20개 모은다. 가장 오래된 유효 예측부터 `i = 0`으로 두고 `exp(-0.01 × i)`를 정규화해 7개 축 모두에 적용한다. 매 주기에 명령 하나만 실행한다.

## 재실행

[로봇과 CAD 자산 준비](../docs/PHASE2_REPRODUCE.md) 중 1절을 완료하고 [ACT 의존성](../requirements-act.txt)을 설치한 `.venv-act`에서 실행한다. 새 작업 공간에서도 학습 파일이나 원시 시연 없이 실행할 수 있다. [평가 코드](../telepix/phase2/submission.py)는 CP3 분할 파일이 없으면 학습 위치 두 곳은 내장된 좌표를 사용하고, 평가 위치 100곳은 [고정 시드](../telepix/phase2/placements.py)로 생성한 뒤 원래 목록의 SHA-256과 대조한다.

아래 명령은 한 셸에서 순서대로 실행한다. 새 폴더에 원본 기록과 결과표를 분리해 저장하므로 저장소에 포함된 결과는 유지된다.

```bash
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
policy=outputs/phase2/submission/policy.pt
work=$(mktemp -d outputs/phase2/reproduction-XXXXXXXX)
echo "$work"

# 학습 위치 두 곳에서 추론과 물리 재생 확인
.venv-act/bin/python -m telepix.phase2.submission run \
  --checkpoint "$policy" --split train2 \
  --output-root "$work/raw" --results-root "$work/reports"

# 고정한 제출 정책으로 평가 위치 100곳에서 자율 실행
.venv-act/bin/python -m telepix.phase2.submission run \
  --checkpoint "$policy" --split test100 \
  --output-root "$work/raw" --results-root "$work/reports"
```

`$work/reports/test100/trials.csv`에는 위치별 판정과 단계별 도달 시각이, `metrics.json`에는 성공 건수·종료 사유·명령 검사 및 재생 검증 건수가 담긴다. `train2`는 동작 점검용이며 평가 분모에서 제외한다. 실행이 끊기면 같은 `work` 경로와 명령으로 재개한다.

각 시도의 예측값으로 요청 명령을 다시 계산하고, 해당 명령을 새 시뮬레이터에 보내 물리 상태와 판정의 일치를 검증한다. [렌더링 반복 검사](../results/phase2/exp4/render_check.json)에서 같은 장면의 RGB 값도 미세하게 달라졌다. 새로 촬영한 영상으로 정책을 다시 실행하면 이 차이가 누적돼 종료 시각이나 사유가 달라질 수 있다.
