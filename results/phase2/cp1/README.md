# Phase 2 CP1 · OreSat 부품 비교 환경

기존 두산 A0912와 Robotiq 2F-85가 있는 장면을 매번 새로 읽고 후보 하나씩만 추가했다. **기준 장면과 치수 대조 검사를 통과했다.** 다음 결과는 위에서 열린 그리퍼를 내리기 위한 공간을 비교한다. 실제 파지와 해제 결과는 CP2에서 따로 평가한다.

[설계](../../../docs/PHASE2_CP1.md) · [CAD 원본, 리비전, 변환 정보](../../../assets/oresat/parts.json) · [기준 장면 실측](reference.json)

[![후보 5종의 분해도와 동일 축척 평면도](overview.png)](overview.png)

## 측정 결과

| 부품별 도면 | CAD 외곽 X × Y × Z, mm | 진입 폭, mm | 중앙에서 한쪽 여유, mm | 90° 회전 시 한쪽 여유, mm | 관측값 |
|---|---:|---:|---:|---:|---|
| [태양광 기판](solar_pcb/comparison.png) | 83 × 100 × 1.6* | 83.0 | +1.061 | −7.439 | [JSON](solar_pcb/measurements.json) |
| [배터리 스위치 핀](inhibit_pin/comparison.png) | 5.4 × 5.4 × 20.6 | 5.4 | +39.861 | +39.861 | [JSON](inhibit_pin/measurements.json) |
| [상단 엔드 캡 기판](end_cap/comparison.png) | 105.6 × 105.6 × 1.6* | 105.6 | −10.239 | −10.239 | [JSON](end_cap/measurements.json) |
| [카드 고정 쐐기](card_wedge/comparison.png) | 72.8 × 6.4 × 2.0 | 72.8 | +6.161 | +39.361 | [JSON](card_wedge/measurements.json) |
| [일반 전자기판](card/comparison.png) | 99.8 × 94.6 × 1.6* | 99.8 | −7.339 | −4.739 | [JSON](card/measurements.json) |
| [참조용 Y 프레임](frame_y/comparison.png) | 83 × 99.5 × 11.5 | 83.0 | +1.061 | −7.189 | [JSON](frame_y/measurements.json) |

별표가 있는 세 부품은 DXF의 외곽을 1.6 mm 두께로 돌출시킨 비교 형상이다. 전자 부품, 태양전지, 커넥터가 추가되면 파지 가능한 곳과 지지면이 달라질 수 있다. 나머지 형상은 STEP에서 변환했다. 핀은 지름 4.5 mm인 축보다 머리의 지름 5.4 mm가 진입 폭을 결정한다.

## 해석과 한계

- [기준 장면](../../../telepix/phase2/scene.py)에서 무부하로 1.2초 동안 개방을 유지하고 네 패드 충돌 상자의 꼭짓점을 측정했다. 패드 내폭은 85.121 mm, 외폭은 101.140 mm, 안쪽 면의 중심은 TCP 기준 Z에서 −14.210 mm다. 외폭에는 패드 뒤의 링크가 포함되지 않는다.
- [계산 코드](../../../telepix/phase2/compare.py)는 로드된 삼각형의 변을 패드의 Y 범위인 약 ±11 mm로 자른 뒤 X 최솟값과 최댓값을 구한다. 중앙에 대칭으로 놓인 경우 한쪽 여유는 내폭과 진입 폭의 차이를 2로 나눈 값이다. 음수는 그 방향에서 진입 공간이 부족한 경우다. 양수인 부품도 파지력·마찰·중심 이동에 따라 미끄러질 수 있다.
- 태양광 기판의 중심이 X 방향으로 1 mm 치우치면 좁은 쪽 여유가 0.061 mm에 불과하다. 중심을 고정하고 수직축 기준 1° 회전시키면 0.862 mm가 남는다. 5°에서는 −0.060 mm다. 실물의 위치 공차로 사용하지 않는다.
- 모든 3D 이미지는 형상을 확인할 수 있도록 부품 중심을 패드 중심에서 51 mm 아래로 분리해 고정한 모습이다. 세 정투영도는 두 중심을 일치시키고 격자 한 칸을 10 mm로 고정했다. 주황색은 화면에 투영한 영역이 겹친 곳이다. 특히 측면도에서 실제로 닿지 않는 물체도 겹쳐 보일 수 있다.
- `unloaded_last_before_contact`는 빈손을 닫을 때 패드 간격이 후보의 진입 폭에 도달하기 직전의 마지막 무부하 샘플이다. 최대 개방보다 넓으면 `null`이다. 이 데이터로 실제 물체에 가해지는 힘을 계산하지 않는다.

## 재검증

[기존 로봇 테스트](../../../tests/test_cp1.py) 8건, [핀 작업 테스트](../../../tests/test_task.py) 5건과 [신규 검사](../../../tests/test_phase2_cp1.py) 9건을 통과했다. 새 장면에서 원본 URDF와 18개 자세의 순기구학을 대조했다. 초기 접촉과 핀·소켓 잔존 여부, 단위·방향 오류, 잘못된 메시 해시, 반복 부품 교체와 외부 장애물 대조군을 검사했다. 오른쪽 패드 바깥쪽에 가상의 벽을 두고 0.5 mm 안쪽에서는 접촉을, 0.5 mm 밖에서는 무접촉을 확인했다. 기존 로봇 XML과 핀 작업 XML은 실행 전후 SHA-256이 같다.

기존 시뮬레이션 환경, [CAD 변환 도구](../../../tools/phase2_cad.py)로 생성한 메시와 한글 글꼴 `fonts-noto-cjk`가 필요하다. 저장소 루트에서 실행한다.

```bash
.venv/bin/python -m unittest discover -s tests -p 'test_cp1.py'
.venv/bin/python -m unittest discover -s tests -p 'test_task.py'
.venv/bin/python -m unittest discover -s tests -p 'test_phase2_cp1.py'
MUJOCO_GL=egl .venv/bin/python -m tools.phase2_cp1 --publish results/phase2/cp1
```

원본 개별 뷰는 `outputs/phase2/cp1/<부품 ID>/`에 저장한다. `--part solar_pcb`를 주면 선택한 후보만 다시 측정한다.
