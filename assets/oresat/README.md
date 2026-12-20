# Phase 2 · OreSat 비교용 CAD

[기계 설계 저장소](https://github.com/oresat/oresat-structure/tree/4c02299f908e8b60afd23ca562b4ec418d51ce56)의 한 리비전에 고정했다. 프로젝트가 2022년 5월부터 보관 자료로 설명하는 SolidWorks 설계다. 최신 Onshape 조립체와의 호환성은 확인하지 않았다.

[부품 5종과 Y 프레임의 기록](parts.json)과 [핀 클램프의 기록](inhibit_clamp.json)에 파일별 URL, Git 블롭 식별자, 원본·변환본 SHA-256, 크기, 좌표 변환, 부피와 균질 재료 가정 시 무게중심을 남겼다. 입력은 mm이고 변환한 OBJ는 m 단위다. MuJoCo에서 별도 배율을 적용하지 않는다.

## 재현

프로젝트 루트에서 CAD 변환 전용 Python 3.12 환경을 한 번 준비한다. 로봇과 정책의 Python 환경은 기존 설정을 유지한다.

```bash
python3 -m venv /tmp/orecad
/tmp/orecad/bin/python -m pip install -r requirements-cad.txt
/tmp/orecad/bin/python -m tools.phase2_cad
.venv/bin/python -m unittest discover -s tests -p 'test_phase2_cad.py' -v
```

[변환기](../../tools/phase2_cad.py)는 `assets/vendor/oresat/original/`의 캐시와 `outputs/oresat-study/`의 조사 사본을 차례로 찾고, 없으면 고정한 원본 URL에서 받는다. 모든 입력은 변환 전 Git 블롭 해시를 확인한다. 캐시가 있으면 마지막 변환 명령에 `--offline`을 붙여 외부 연결 없이 재생성할 수 있다. 원본과 OBJ는 Git에서 제외한 `assets/vendor/oresat/`에 두고, 변환 명세와 참조값은 이 디렉터리에 보존한다.

## 기하와 한계

| ID | 자료 | OBJ 축별 크기 (mm) | 기준점과 형상 |
|---|---|---|---|
| `solar_pcb` | 기판 DXF | 83 × 100 × 1.6 | 외곽 R2 mm와 Ø2.1 mm 구멍 8개, 10 × 16 mm 창 2개를 반영했다. |
| `frame_y` | 1U Y 프레임 STEP | 83 × 99.5 × 11.5 | 바깥면이 +Z다. 프레임 중심을 기판 중심보다 +Y로 0.25 mm 이동하면 8개 구멍의 축이 일치한다. |
| `inhibit_pin` | 스위치 핀 STEP | 5.4 × 5.4 × 20.6 | 머리는 +Z에 있고 지름은 5.4 mm다. 축 지름은 4.5 mm다. 안쪽 막힌 구멍과 끝의 곡면을 포함한다. |
| `inhibit_clamp` | 일반형 클램프 STEP | 12.6 × 10 × 25 | 유일하게 원점을 구멍 입구 중심에 둔다. STEP 구멍 지름은 4.75 mm이고 가이드 길이는 4.8 mm다. |
| `end_cap` | 1U +Z 기판 DXF | 105.6 × 105.6 × 1.6 | 중앙 개구부와 모서리 홈을 반영했다. 두께는 가정값이다. |
| `card_wedge` | 카드 고정 쐐기 STEP | 72.8 × 6.4 × 2 | 긴 방향을 X축에 둔다. |
| `card` | 일반 카드 DXF | 99.8 × 94.6 × 1.6 | 외곽 가공선에서 측정했다. 길이 보조선은 제외했다. 두께는 가정값이다. |

- 태양광 기판 두께와 구멍 해석에는 [별도 1U KiCad 기판 설계](https://github.com/oresat/oresat-solar-hardware/blob/2be97dc431706d57386c4c4c96ae98f98445a45f/1u_panel/kicad/1u_panel.kicad_pcb)를 참고했다. 두 설계의 모서리 반경 등이 다르므로 조립 검토용 기준으로만 사용한다. 셀과 커넥터, 세부 탭 구멍, 기타 실장품은 생략했다. 실제 조립체의 두께와 접촉 허용 영역, 질량은 별도 확인이 필요하다.
- 클램프를 제외한 부품의 원점은 각 축 최솟값과 최댓값의 중점이다. 클램프 원점은 STEP 좌표에서 (3.5, 4.9, 12.5) mm다. 변환식은 `p_obj_m = 0.001 × rotation @ (p_source_mm − source_center_mm)`다. DXF를 입체로 표현할 때 바닥면을 Z=0으로 두고 두께만큼 돌출한 좌표를 사용한다.
- STEP은 Open CASCADE에서 선형 편차 0.005 mm, 각도 편차 0.16 rad로 삼각형을 생성한다. DXF 원호는 편차 0.003 mm로 선분화하고 닫힌 외곽과 선택한 구멍을 사용한다. STEP의 `uniform_inertia_over_mass_mm2`는 질량중심 기준 관성 텐서를 질량으로 나눈 값이다. 단위가 kg·m²인 관성은 이 값에 kg 단위 질량과 10⁻⁶을 곱한다.
- OBJ는 시각화와 치수 대조용이다. 조립 시험에서 접촉을 계산하는 형상은 별도 정의한다. 소켓이나 슬롯을 포함하는 메시 전체를 단일 볼록 형상으로 취급하면 빈 공간이 막힐 수 있다.

## 출처

Portland State Aerospace Society © 2018–2021. [원본 저장소 고지](https://github.com/oresat/oresat-structure/blob/4c02299f908e8b60afd23ca562b4ec418d51ce56/README.md#license)와 [CERN OHL v2 원문](https://github.com/oresat/oresat-structure/blob/4c02299f908e8b60afd23ca562b4ec418d51ce56/LICENSE/cern_ohl_s_v2.pdf)을 확인할 수 있다. 2026-12-18에 부품별 비교를 위해 위의 단위 변환, 좌표 변환, 기판 돌출과 메시 변환을 적용했다.
