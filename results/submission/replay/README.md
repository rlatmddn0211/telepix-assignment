# 최종 평가 100건의 명령 재생

제출 당시 ACT가 보낸 명령으로 두산 A0912와 Robotiq 2F-85의 움직임을 MuJoCo에서 다시 계산한다. [**제출 기록 100건 모두 재생 결과가 일치했다.**](verified.log) 파지에 실패한 사례도 같은 시각에 같은 상태로 실패하면 재생 검사를 통과한다. [최종 자율 조립 결과](../test100/metrics.json)는 100건 중 성공 0건이다.

## 실행

[환경 설치 안내 1절](../../../docs/PHASE2_REPRODUCE.md)에 따라 `.venv`, 로봇 XML과 OreSat 메시를 준비한 뒤 저장소 루트에서 실행한다. CPU로 동작하며 학습 데이터, 정책 가중치, PyTorch, GPU, 디스플레이가 필요 없다.

```bash
# 첫 사례 한 건을 확인
.venv/bin/python -m tools.replay_submission

# 원하는 위치를 지정
.venv/bin/python -m tools.replay_submission --trial test_04_01

# 프로세스 4개로 전체 100건을 검증하고 원래 순서대로 출력
.venv/bin/python -m tools.replay_submission --all
```

총 12,012개 명령 중 600개는 초기 자세 유지 명령이고 11,412개는 ACT가 보낸 명령이다. 첫 사례 `test_00_00`에는 초기 자세 유지 명령 6개와 ACT의 명령 79개가 있다. 마지막 명령을 수행하던 4,221 ms에 판정기가 `no_grasp`로 종료한다.

## 검증 범위

1. [재생 도구](../../../tools/replay_submission.py)가 [파일 해시](manifest.json)와 [위치 목록](../splits/test.json), [위치별 판정표](../test100/trials.csv)를 대조한다. 각 행의 `audit_sha256`으로 보관한 원본 `audit.json`을 검증하고 그 안의 해시로 `trial.json`을 확인한다.
2. 각 위치에서 시뮬레이터를 초기화한 뒤 제한기 적용 전 7차원 명령을 50 ms마다 전달한다. 관절과 기판의 움직임은 물리 시뮬레이션으로 계산한다.
3. 초기 상태와 매 명령 종료 시점의 MuJoCo 적분 상태 서명을 원본과 비교한다. 제한기를 거친 전체 명령과 1 ms 간격의 물리 측정값도 각각 SHA-256으로 대조한다. 종료 시각, 단계별 사건, 오차와 판정까지 일치해야 통과한다.

[commands.npz](commands.npz)는 각 위치 ID별로 `_request`(float64 명령), `_signature`(시점별 SHA-256), `_hashes`(제한 후 명령과 물리 기록의 SHA-256), `_audit`과 `_trial`(원본 JSON 바이트)을 담는다. 압축본을 만들 때 전체 원본 기록의 파일 해시를 확인했다. 영상 프레임, 예측 묶음, 전체 원본 `trace.npz`는 배포본에서 제외해 사용자가 이들 파일을 직접 다시 해시할 수는 없다.

이 검사는 카메라를 렌더링하거나 정책을 다시 호출하지 않는다. 새 관측에 따른 자율 실행은 [가중치 복원 및 실행 안내](../../../weights/README.md)를 따른다. 기준 환경은 Ubuntu 24.04 ARM64, Python 3.12.3, NumPy 2.3.5, MuJoCo 3.3.0이다. 다른 CPU나 수치 연산 환경에서 반올림 차이가 생기면 엄격한 상태 서명 검사가 실패할 수 있다.
