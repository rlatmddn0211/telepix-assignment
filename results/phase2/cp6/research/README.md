# 복구 시연이 늘 때 정상 파지 성능은 왜 떨어지는가

OreSat 태양광 기판 조립 · Phase 2 CP6 문헌 조사 · 2026년 12월 20일

**연구 질문**  
복구 시연을 함께 학습하면 오류 상황에서의 동작이 좋아져도 정상 접근이나 파지 유지가 약해질 수 있는가? 이 현상을 줄이려면 ACT가 어떤 시점에 어떤 정보를 사용해야 하는가?

**판정**  
고정된 200K ACT에서 같은 100K 업데이트를 추가한 두 실험 중 95:5 혼합 학습안을 채택할 근거는 부족하다. 동일 검증 20곳에서 파지는 Base 7회, Recovery 0회였고 최종 조립은 둘 다 0회였다. 시작 상태를 통제하면 복구 학습의 이득이 나타나는 지점과 손실이 나타나는 지점이 분리된다. 복구 시연을 보존하고 정상 동작을 보호하는 방식으로 다시 사용해 볼 근거가 있다.

[11편에서 추린 적용 순서와 CP6 학습 시작점 추가 검산](applications.md)

### 근거의 범위

SciSpace 검색과 원 논문, 공개 부록, 저자 프로젝트를 확인한 집중 문헌 검토다. 로봇 조작에서 교정 시연 추가 전후, 정상·교란 출발 비교, ACT 단계 전환, 그리퍼의 관측과 제어를 분리해 평가한 연구를 우선했다. 인용 색인에 없는 최신 프리프린트는 원문에서 별도로 확인했다. 서로 다른 논문의 성공률을 합치거나 순위화하지 않았다. 동료 심사를 거친 연구와 공개 원고를 구분했다.

## 1. CP6에서 실제로 검증한 것

| 비교 기준 | Base 300K | Recovery 300K | 해석 |
|---|---:|---:|---|
| 학습에 사용한 합성 ±Y 쌍에서 첫 200ms 양방향 명령 일치 | 69/99 | 85/99 | 훈련 표본에 대한 방향 반응 |
| 200K가 잘못 접근한 동일한 40개 상태에서 7초 내 파지 | 0/40 | 2/40 | 약한 국소적 개선 신호 |
| 전문가가 정렬을 마친 같은 40개 상태에서 5초 내 파지 | 22/40 | 4/40 | 정상 단계 전환 손실 |
| 전문가가 파지를 마친 같은 40개 상태에서 3초 내 50mm 상승 후 1초 유지 | 27/40 | 8/40 | 후속 동작의 손실 |
| 초기 상태부터 자율 실행한 검증 20곳의 파지 | 7/20 | 0/20 | 실용적 회귀 |
| 같은 검증 20곳의 조립 완료 | 0/20 | 0/20 | 최종 성능 개선 없음 |

[원래 실패 분석과 측정 정의](../diagnosis/README.md) · [시작 상태별 320개 진단](../diagnosis/handovers.csv) · [샘플 노출 수](../diagnosis/labels_exposure.json)

모든 시뮬레이션에서 같은 정책이 매 순간 동일한 관측을 받지는 않는다. 첫 예측 이후에는 이전 행동이 다음 관측에 영향을 준다. 그러므로 고정 관측의 명령 평가, 동일 상태에서 시작한 짧은 실행, 초기화부터 전체 실행을 구분한다. 40곳은 복구 학습에 노출된 위치이며 99쌍은 26곳에서 파생됐다. 한 시드와 고정 검증 20곳만으로 복구 학습 전반의 효과나 재현성을 확정할 수 없다.

## 2. 정상 성능과 복구 성능이 반대로 움직인 사례

### 재정렬을 기다리도록 가르치면 정상 실행도 바뀐다

Haoyun Yang 외는 OpenVLA-OFT가 접근 중 외란을 받았을 때 재정렬까지 그리퍼를 열어 두는 시연을 추가했다. LIBERO-Long 5개 과제에서 과제별 50개 초기 상태를 평가했다. 같은 학습 설정의 대조군과 복구 조건 R1을 짝지어 비교한 결과다. [Not Where You Think, 그림 4b 및 보충자료 S5.9, 표 S33](https://arxiv.org/html/2612.03212v1) · 2026년 12월 프리프린트

| 평가 조건 | 시드 1 | 시드 2 |
|---|---:|---:|
| 외란 없는 과제 성공률 | 92.8% → 80.0% | 85.6% → 58.4% |
| 접근 중 외란이 있을 때 조건부 실패율 | 57.8% → 44.3% | 64.9% → 33.4% |

조건부 실패율의 분모는 각 정책이 외란 없이 성공한 초기 상태다. 분모가 정책별로 달라진다. R1의 복구 표본 비율은 26%였고 우리 실험은 5%다. 재정렬을 기다리지 않는 별도 대조군도 정상 성능이 내려갔다. 따라서 개방 유지 라벨 하나만 원인으로 지목할 수 없다.

### 같은 2F-85에서 재시도 성공이 작업 성공을 보장하지 않았다

Yifei Yang 외는 UR5와 Robotiq 2F-85로 오븐을 열었다. 시뮬레이션으로 학습한 정책을 실물에서 조건별 20회 실행했고, 그중 10회는 그리퍼를 강제로 닫았다. [IROS 2025 논문 §V-C, 표 IV, 그림 4b](https://arxiv.org/html/2503.23835v1#S5.SS3) · [실험 영상의 Ablation – Gripper Randomization](https://yifei-y.github.io/project-pages/Pseudo-Tactile-Feedback/)

| Diffusion Policy 실험 | 교란 후 재시도 | 전체 파지 | 오븐 열기 완료 |
|---|---:|---:|---:|
| 기본 시연 | 30% | 30% | 30% |
| 물체 없이 닫히는 상황 포함 | 100% | 75% | 0% |
| 기본 시연과 손가락 관절각 기반 빈손 감지 | 100% | 80% | 80% |

재시도는 교란 후 다시 열고 파지를 시도한 경우다. 손잡이를 잡고도 그리퍼를 다시 열고 닫으며 당기기에 실패하는 사례가 보고됐다. 같은 표의 ACT도 빈손 사례를 포함했을 때 재시도 100%, 전체 40%였다. 비교 가능한 ACT의 빈손 사례 미포함 행은 없다. 논문의 제어기는 닫았으나 물체가 없을 때 재개방한다. CP6에서 진단한 파지 후 닫힘 유지와는 적용 시점과 동작이 다르다.

### 실패 상태를 복원해 전문가가 성공시켜도 비용이 생긴다

[Kintsugi-VLA, 표 IV](https://arxiv.org/html/2609.31048v1)에서는 Franka 시뮬레이션에서 실패 상태를 복원하고 전문가 시연을 생성해 SmolVLA를 학습했다. 정상 시연만 사용한 V0에 비해 선별 복구 V3의 교란 상태 전체 실행 성공률은 55.7%에서 63.4%로 올랐다. 정상 실행은 76.8%에서 74.7%로 낮아졌다. 저자는 한 종류의 조작 과제에서 얻은 집계치로 학습 시드 간 분산과 통계적 유의성을 입증하지 못했음을 밝힌다. 복구 상태 선별과 평가 방식의 참고 사례다.

## 3. 교정 동작이 정상 행동을 덮어쓰지 않게 하는 방법

**REBOOT의 실제 기여.** [REBOOT §5.1](https://arxiv.org/html/2609.22591v1#S5.SS1)은 18개 정밀 조립·분해 과제에서 정상 시연 1,080개와 복구 시연 1,080개를 수집했다. 810회 실행은 기존 정책의 단계별 실패를 조사한 기록이다. 정상 시연과의 통합, 복구 구간만 학습, 실패 구간 제외 방식의 우열은 후속 연구로 남겨 두었다. CP6의 95:5 배합은 우리 프로젝트에서 선택한 실험 조건이다.

**비슷한 관측에서 정반대 행동이 필요해지는 문제.** [Chen 외, IEEE/ASME Transactions on Mechatronics, 표 II](https://arxiv.org/html/2605.29407v1#S4.T2)의 옷걸이 작업에서 복구 시연 추가로 단일 과제 ACT의 정상 성공은 8/20에서 16/20으로 올랐다. 그러나 정렬 교란의 성공은 1/10이었다. 삽입과 후퇴 사이에서 진동하는 현상이 있었다. 별도의 복수 과제 비교에서 단계 조건이 없는 ACT-MR은 정상 9/20, 정렬 교란 0/10이었고, 단계 정보를 내부 특징에 반영하는 FiLM 조건은 각각 18/20, 8/10이었다. 의류 작업이고 단계 추정에 힘 정보도 쓴다. 단일 과제 행과 복수 과제 행을 직접 빼서 효과 크기를 계산할 수 없다.

**기본 정책을 보존한 교정.** [Xu 외, CR-DAgger §4.4, 그림 9](https://arxiv.org/html/2506.16685v5#S4.SS4)는 실제 책장 넘기기와 벨트 조립에서 교정 자료로만 일반 정책을 미세조정하면 기존 정책보다 성적이 낮아질 수 있음을 보여 준다. 초기 자료와 교정 자료를 합쳐 처음부터 학습한 조건은 과제별 증감 방향이 달랐다. 기본 정책을 고정한 채 수정량을 별도로 학습하는 방법을 비교했다. 힘 피드백과 별도 교정 정책을 사용하므로 CP6의 혼합 미세조정과 조건이 다르다. [학회 및 저널 정보](https://compliant-residual-dagger.github.io/)

**어느 상태에서 교정을 허용할지 학습.** [Ge 외, EgoRecovery §4.4, 표 2](https://arxiv.org/html/2607.19745v1#S4.T2)의 실제 로봇 4개 과제에서 교정 신호가 항상 작동할 때 정상·복구 출발 평균은 70%·70%였다. 전체 방법은 80%·85%였다. 사람의 복구 시연을 직접 혼합한 조건은 71.2%·71.2%였다. 사람 시연을 로봇에 전이하는 연구이므로 수치의 직접 이식은 어렵다. 정상 동작을 보존하면서 교정 진입 시점을 따로 평가할 이유를 제공한다.

## 4. ACT가 다시 예측할 때 파지력을 잃는 현상

[ACT 원 논문, 그림 5 및 8b](https://arxiv.org/pdf/2304.13705#page=9)은 매 제어 시점에 다시 질의하고 서로 다른 시점에 모델이 예측한 **같은 실행 시각**의 명령을 지수 가중 평균한다. 인접한 실제 동작을 시간축으로 평균하는 방법과 구별한다. 별도 조정한 설정에서 시뮬레이션 4조건 평균 약 3.3%p의 개선을 보고했다. 또 벨크로 끈을 다루는 실제 작업에서 너무 일찍 그리퍼를 닫고 정밀 삽입을 놓치는 실패도 보고했다.

현재 [ACTRunner](../../../../telepix/cp4_policy.py)는 20Hz에서 20개를 예측하고 앞 4개만 사용한 뒤 다시 질의한다. [기존 재생 진단](../diagnosis/grip_replay.csv)에서 세 모델의 하중 상실 사례 32건 중 29건은 직전 예측의 같은 시각 그리퍼 값만 사용해도 원래 실패 시점까지 하중을 유지했다. 이 진단은 후향적으로 마지막 질의를 골랐고 원 논문 앙상블을 그대로 구현하지 않았다. 실제 적용에서는 언제 실패할지 모른다. 따라서 모든 질의에 일관되게 적용하는 전향적 검증이 필요하다.

[Lu 외, ICLR 2026, 그림 1](https://arxiv.org/html/2602.12032v1)은 동작이 전환되는 구간에서 관절 등 내부 상태 의존이 커지고 영상의 역할이 약해질 수 있음을 보고했다. [Long 외, 2026년 프리프린트, 그림 7](https://arxiv.org/html/2610.02813v1#S5.SS3)은 같은 단계의 다른 실행과 관절 상태 또는 영상을 교환했을 때 ACT의 출력 변화를 비교했다. 기본 융합에서는 상태 교환에 더 민감했다. 우리 [입력 교환 진단](../diagnosis/replan.csv)도 32건 모두 팔 관절각 변화의 기여 절댓값이 가장 컸다. 우리는 연속 두 시점의 첫 그리퍼 예측을 비교했다. 관절각 자체를 제거해야 한다거나 모델이 영상을 무시한다고 단정할 수 없다.

[Ankile 외, ICRA 2025, 부록 H·J](https://arxiv.org/html/2407.16677v4)는 정밀 조립에서 기본 정책이 파지 전 팔을 회수하는 문제를 기록했다. 기존 정책을 고정하고 더 자주 보정하는 별도 정책을 학습했으며 제한된 조건에서 ACT 기반 실험도 했다. CP6처럼 전체 조립 성공이 0인 조건에서는 강화학습으로 바로 전환하기보다 기본 정책이 어느 단계까지 도달 가능한지부터 검증하는 편이 합리적이다.

## 5. 2F-85 선행연구를 우리 관측에 대조한 추가 확인

Base 300K의 기존 train50 기록만 다시 읽었다. 직전 닫힘 명령이 0.032±0.0005인 시점 중 시연별·상태별 첫 표본을 썼다. 좁은 명령 범위는 전문가의 파지 유지 명령 근처에서 비교하기 위해 선택했다. 완료된 파지와 접촉 여부를 사후 판정하는 데만 시뮬레이터 참값을 썼다.

| 관찰 시점 | 파지 확정 후 양측 하중 유지 | 아직 한 번도 접촉하지 않음 | 접촉 이력이 있는 그 밖의 상태 |
|---|---|---|---|
| 50ms 제어 경계 | 16개, 82.951–82.969mm | 8개, 82.869–83.025mm | 32개, 83.018–83.160mm |
| 200ms ACT 질의 경계 | 16개, 82.951–82.967mm | 8개, 82.788–82.883mm | 25개, 82.962–83.108mm |

50ms 간격에서는 아직 닿지 않은 경우의 측정 범위가 파지 범위를 포함한다. 200ms 간격에서는 접촉 이력이 있으나 파지 유지로 확정되지 않은 25개 중 6개의 간격이 파지 유지 표본의 최솟값과 최댓값 사이에 들었다. 동일 실행에서 여러 상태가 관찰될 수 있다. 작은 시뮬레이션 표본이므로 오분류율이나 실물 센서 정확도를 추정하지 않았다. **한 시점의 간격 기준 하나로 그리퍼를 잠그기에는 근거가 부족하다.** 직전 명령과 측정 간격이 어떻게 변했는지, 실제로 물체가 함께 움직이는지까지 함께 평가할 이유가 있다.

[측정 자료](gap_train50.csv) · [재현 코드](gap_audit.py). 저장소 루트에서 `.venv/bin/python results/phase2/cp6/research/gap_audit.py`로 재생성한다.

## 6. 다음 실험 제안

1. **재학습 없이 실행 방식부터 분리한다.** Base 300K와 동일한 초기 위치에서 4스텝 실행을 기준으로 삼는다. 동일 질의 주기에서 그리퍼만 겹치는 예측을 사용한 조건을 먼저 비교한다. 이후 매 스텝 새로 질의하는 조건과 매 스텝 질의에 원 논문의 앙상블을 더한 조건을 분리한다. 이렇게 해야 추론 빈도와 예측 조합의 효과를 구별할 수 있다. 파지 전 닫힘 지연, 파지 후 하중 상실, 50mm·1초 유지, 빈손 이송, 안착 후 해제까지 본다.
2. **접촉 전 X 정렬과 접촉 후 하중 유지를 분리한다.** 83mm 기판의 명목 한쪽 여유는 약 1.06mm다. Recovery 300K의 검증 충돌 12건은 모두 그 여유를 넘어섰다. X 오차가 여유 밖이면 재정렬하고 여유 안에 들어온 경우 하강으로 넘어가는 표본을 쌍으로 비교한다. 배포 정책에는 관측으로 추정 가능한 신호만 허용한다.
3. **복구가 정상 동작을 방해하는지 통제한다.** 동일 부모, 동일 업데이트 수와 표본 예산에서 정상 시연, 현재 혼합, 단계별 노출을 맞춘 혼합, 동결한 Base와 필요할 때만 활성화되는 별도 교정 모듈을 비교한다. 현재 복구 시연은 200K 실패에서 나왔다. 300K의 실패를 쓰는 경우에는 같은 부모와 같은 실패 상태로 대조군도 새로 구성한다. 300K에서 재수집한 효과와 구조 변경의 효과를 섞지 않는다.
4. **판정은 출발 조건별로 한다.** 정상 초기화, 실제 실패 복원, 전문가 정렬 직후, 이미 파지한 상태를 분리한다. 정상 파지율과 복구 후 작업 복귀율을 둘 다 기록한다. 사용자 목적은 기판 조립이므로 최종 조립도 별도로 보고한다. 학습용 은행으로 개발하고 복수 시드와 고정된 검증 은행을 사용한다. 최종 시험 위치는 선택 과정에서 열지 않는다.

## 서지와 자료 범위

아래는 SciSpace로 찾은 관련 논문의 색인이다. 수치와 저자명은 위에 연결한 원문과 부록을 우선했다.

- Yifei Yang 외, IROS 2025. [Disambiguate Gripper State in Grasp-Based Tasks: Pseudo-Tactile as Feedback Enables Pure Simulation Learning](https://scispace.com/papers/disambiguate-gripper-state-in-grasp-based-tasks-pseudo-k3aj6u1r9nzs?utm_source=chatgpt&utm_medium=tool)
- Dayuan Chen 외, IEEE/ASME Transactions on Mechatronics 2026. [Phase-Conditioned Imitation Learning With Autonomous Failure Recovery for Robust Deformable Object Manipulation](https://scispace.com/papers/phase-conditioned-imitation-learning-with-autonomous-failure-9w80jhv4pdd0?utm_source=chatgpt&utm_medium=tool)
- Xiaomeng Xu 외, NeurIPS 2025. [Compliant Residual DAgger: Improving Real-World Contact-Rich Manipulation with Human Corrections](https://scispace.com/papers/compliant-residual-dagger-improving-real-world-contact-rich-kjtzzn70a0ed?utm_source=chatgpt&utm_medium=tool)
- Tony Z. Zhao 외, RSS 2023. [Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware](https://scispace.com/papers/learning-fine-grained-bimanual-manipulation-with-low-cost-3gvvoumk?utm_source=chatgpt&utm_medium=tool)
- Jingxian Lu 외, ICLR 2026. [When would Vision-Proprioception Policies Fail in Robotic Manipulation?](https://scispace.com/papers/when-would-vision-proprioception-policies-fail-in-robotic-vbbcc63crule?utm_source=chatgpt&utm_medium=tool)
- Lars Ankile 외, ICRA 2025. [From Imitation to Refinement - Residual RL for Precise Assembly](https://scispace.com/papers/from-imitation-to-refinement-residual-rl-for-precise-9ug31kwblf8q?utm_source=chatgpt&utm_medium=tool)
- Nana Yaw Owusu Ofori-Ampofo 외, 2026 프리프린트. [REBOOT: From Failure to Recovery - A Dataset and Benchmark for Precision Assembly](https://scispace.com/papers/reboot-from-failure-to-recovery-a-dataset-and-benchmark-for-37c9b29k3id6?utm_source=chatgpt&utm_medium=tool)
- Ivan Snegirev 외, 2026 프리프린트. [Kintsugi-VLA: Turning Failed Robot Rollouts into Recovery Data through Interventional Recoverability](https://scispace.com/papers/kintsugi-vla-turning-failed-robot-rollouts-into-recovery-wy2tre9grpxo?utm_source=chatgpt&utm_medium=tool)
- Zuhao Ge 외, 2026 프리프린트. [EgoRecovery: Acquiring Failure Recovery Ability Through Human Recovery Demonstration](https://scispace.com/papers/egorecovery-acquiring-failure-recovery-ability-through-human-w5hk9m1mjmgi?utm_source=chatgpt&utm_medium=tool)

추가로 원문에서 확인한 최신 프리프린트 두 편이다.

- Haoyun Yang 외, 2026. [Not Where You Think: Which Steps Matter to Robot Policies](https://arxiv.org/abs/2612.03212).
- Jieting Long 외, 2026. [Register-Routed Delayed Fusion: Rewiring Shortcut-Prone Observation Fusion in Visuomotor Imitation](https://arxiv.org/abs/2610.02813).

문헌과 저장된 실행 데이터를 비교했다. 추가 모델 학습이나 제어기 변경, 평가 위치를 활용한 임곗값 최적화는 진행하지 않았다.
