# Phase 2 CP2 · OreSat 장착면과 조립 치수의 근거

2026-12-18 기준으로 [OreSat 구조 저장소](https://github.com/oresat/oresat-structure/blob/4c02299f908e8b60afd23ca562b4ec418d51ce56/README.md)의 커밋 `4c02299f`과 [1U 태양광 기판 설계](https://github.com/oresat/oresat-solar-hardware/blob/2be97dc431706d57386c4c4c96ae98f98445a45f/1u_panel/kicad/1u_panel.kicad_pcb)의 커밋 `2be97dc4`를 대조했다. 구조 저장소는 2022년 5월 이후 보관본이다. 아래 값은 해당 파일의 공칭 치수이며 현재 Onshape 조립체 또는 비행품과의 완전한 일치는 미확인이다. 별도 표기가 없는 길이 단위는 mm다.

## 태양광 기판과 Y 프레임

**기판의 중심을 Y 프레임의 외곽 중심보다 도면 아래로 0.25 mm 내려야 여덟 체결 구멍의 중심이 일치한다.** 좌표는 [Y 프레임 Rev D 도면](https://github.com/oresat/oresat-structure/blob/4c02299f908e8b60afd23ca562b4ec418d51ce56/Frames/build/1U/1U_Y.pdf) 3쪽의 외측 정면 기준이다. 기판 중심을 프레임 외곽 중심에 그대로 두면 평행하고 회전 오차가 없어도 0.25 mm 오차가 생긴다.

| 비교 항목 | 확인한 값과 근거 |
|---|---|
| 기판 외곽 | [SolarModulePCB.DXF](https://github.com/oresat/oresat-structure/blob/4c02299f908e8b60afd23ca562b4ec418d51ce56/Solar/build/SolarModulePCB.DXF)에서 83 × 100, 모서리 R2다. 중심 기준 좌우 끝은 ±41.5이고 양쪽 직선은 각각 96이다. |
| 기판 구멍 | DXF에 동심원이 있어 [1U KiCad의 드릴 정의](https://github.com/oresat/oresat-solar-hardware/blob/2be97dc431706d57386c4c4c96ae98f98445a45f/1u_panel/kicad/1u_panel.kicad_pcb#L3021-L3028)를 대조했다. Ø2.1 비도금 구멍 8개가 기판 중심 기준 X = ±39.5, Y = ±15 및 ±45에 있다. |
| 기판 두께 | [1U KiCad](https://github.com/oresat/oresat-solar-hardware/blob/2be97dc431706d57386c4c4c96ae98f98445a45f/1u_panel/kicad/1u_panel.kicad_pcb#L1-L6)는 1.6을 지정한다. 이 KiCad의 [모서리와 내부 컷아웃](https://github.com/oresat/oresat-solar-hardware/blob/2be97dc431706d57386c4c4c96ae98f98445a45f/1u_panel/kicad/1u_panel.kicad_pcb#L2955-L3019)은 구조 DXF와 차이가 있어 1.6은 비교 모형의 가정으로 쓴다. |
| 프레임 구멍 | 도면 A1~A8은 M2×0.4, 밑구멍 Ø1.6이다. [Y 프레임 STEP](https://github.com/oresat/oresat-structure/blob/4c02299f908e8b60afd23ca562b4ec418d51ce56/Frames/build/1U/1U_Y.STEP)에서 이 구멍들의 축은 X = ±39.5, Y = −45.25, −15.25, 14.75, 44.75이다. |
| 외측 장착면 | 원본 STEP 기준 Z = −3이고 프레임의 범위는 X = ±41.5, Y = ±49.75, Z = −3~8.5다. 외곽 상자 중심을 원점으로 옮겨 Y축으로 180° 돌리면 장착면이 위로 향하고 중심 위로 5.75가 된다. X축으로 돌리면 Y 오프셋의 부호도 바뀐다. |

### 모서리 레일과 손가락

[Y 프레임 도면](https://github.com/oresat/oresat-structure/blob/4c02299f908e8b60afd23ca562b4ec418d51ce56/Frames/build/1U/1U_Y.pdf) 3쪽과 [+X 프레임 도면](https://github.com/oresat/oresat-structure/blob/4c02299f908e8b60afd23ca562b4ec418d51ce56/Frames/build/1U/1U_plusX.pdf) 2·4쪽의 공통 연결축을 맞췄다. Y 프레임의 외측면에서 E·K축까지 거리는 8.55, +X 프레임의 바깥 모서리에서 A축까지 거리는 5.55다. H·F축과 E축의 거리도 각각 5와 2다. 두 차가 모두 3.0이므로 정상 조립 시 Y면의 기판 지지면이 인접 레일 상면보다 3.0 높다고 추정할 수 있다. [전체 외형도](https://github.com/oresat/oresat-structure/blob/4c02299f908e8b60afd23ca562b4ec418d51ce56/OreSatDrawings/OreSat0%20Dimensional%20Drawing%201.1.0%202021-06-18.pdf)와 [+X STEP](https://github.com/oresat/oresat-structure/blob/4c02299f908e8b60afd23ca562b4ec418d51ce56/Frames/build/1U/1U_plusX.STEP)도 함께 확인했다.

- 평면 근사에서 레일은 좌우 |X| = 41.5~50, Y = ±56.75에 걸친다. 레일 높이는 지지면에서 −3.0이다. 실제 모따기·체결부를 생략한 치수다.
- 기판의 양쪽 가장자리를 잡으면 패드와 레일은 위에서 볼 때 겹친다. 이때 패드 최하단과 레일의 높이 차이를 검사한다. 손가락이 지지면 아래 3.0 이상 내려가면 레일과 간섭할 수 있다. 그리퍼의 개폐에 따라 패드 끝이 움직이므로 해제 전후도 검사한다.
- 구멍 Ø2.1과 명목 나사 Ø2.0을 동심의 이상적인 원통으로 가정한 반경 여유는 0.05다. 가공 공차, 위치도, 나사산, 기울기를 포함한 실제 허용 오차는 별도다. 안착 평가는 각 구멍의 중심 오차 최댓값을 남기고, 넓은 허용 범위를 쓰는 예비 배치는 체결 가능한 정렬과 구분한다.
- [실제 태양광 모듈](https://www.oresat.org/technologies/cubesat-subsystems)은 태양전지와 전력 회로를 포함한다. 이 자료만으로 완성품 질량, 무게중심, 접촉 가능한 표면, 파지력 한계, 커넥터 정합을 확정할 수 없다.

## 배터리 스위치 핀과 클램프

[핀 Rev B 도면](https://github.com/oresat/oresat-structure/blob/4c02299f908e8b60afd23ca562b4ec418d51ce56/BatteryCard/InhibitSwitch/build/OreSat_InhibitPin.pdf)과 [핀 STEP](https://github.com/oresat/oresat-structure/blob/4c02299f908e8b60afd23ca562b4ec418d51ce56/BatteryCard/InhibitSwitch/build/OreSat_InhibitPin.STEP)에서 총길이 20.6, 축 Ø4.5, 머리 Ø5.4 × 2.0, 끝단 R0.5를 확인했다. 축은 머리에서 18.6 돌출된다. 원본 좌표의 +Y가 머리에서 끝단으로 향한다. 내부에는 단차가 있는 막힌 구멍이 있다.

**공개된 Normal 클램프의 도면과 STEP은 서로 다르다.** 실제 검증에 쓰는 지름과 출처를 구분해야 한다.

| 자료 | 관통 구멍 | Ø4.5 축과의 공칭 반경 여유 |
|---|---|---|
| [Normal 클램프 Rev B 도면](https://github.com/oresat/oresat-structure/blob/4c02299f908e8b60afd23ca562b4ec418d51ce56/BatteryCard/InhibitSwitch/build/OreSat_InhibitClampNormal.pdf) 2쪽 | Ø4.8, 허용 편차 +0.10 / 0 | 0.150 |
| [Normal 클램프 STEP](https://github.com/oresat/oresat-structure/blob/4c02299f908e8b60afd23ca562b4ec418d51ce56/BatteryCard/InhibitSwitch/build/OreSat_InhibitClampNormal.STEP#L520) 원통면 #494·#1053 | R2.375, Ø4.75 | 0.125 |

클램프 외곽은 12.6 × 10 × 25로, 4.8 길이의 막힌 쪽 벽에 축 방향으로 관통 구멍이 있다. 이어지는 20.2 구간은 위아래 턱 사이 5.8이 열린 형상이다. STEP의 구멍 중심축은 원본 좌표 (3.5, 4.9, 12.5)에서 −Z 방향이다. 머리 밑면이 벽에 닿을 때까지 밀어 넣으면 손가락으로 잡을 수 있는 노출 높이는 2.0에 불과하다. 넓은 패드로 축을 잡고 끝까지 삽입할 수 있는지는 따로 확인해야 한다. 이 구멍만 모사하면 핀과 클램프의 정적 끼움만 평가한다. 스위치의 실제 작동에는 배터리 카드, [푸시 플레이트](https://github.com/oresat/oresat-structure/blob/4c02299f908e8b60afd23ca562b4ec418d51ce56/BatteryCard/InhibitSwitch/build/OreSat_PushPlate.pdf) 등 주변 부품이 관여한다.

## 카드 웨지와 프레임

[Card Wedge Rev B](https://github.com/oresat/oresat-structure/blob/4c02299f908e8b60afd23ca562b4ec418d51ce56/Frames/build/CardWedge.PDF)와 [STEP](https://github.com/oresat/oresat-structure/blob/4c02299f908e8b60afd23ca562b4ec418d51ce56/Frames/build/CardWedge.STEP)은 72.8 × 6.4 × 2.0 외곽에 45° 경사면이 있는 부품이다. M2 탭 세 곳의 간격은 22다. Y 프레임 STEP의 Ø2.4 구멍 묶음도 X = −22, 0, +22이며, 카드 한 줄의 구멍 세 개와 대응한다. 프레임 내부의 74 폭과 웨지 길이 차이는 1.2다. 중앙에 놓으면 각 끝에 0.6씩 남는다. 72.8 방향으로 부품만 잡아도 양쪽 끝에 패드 두께를 위한 공간이 부족할 수 있다. 웨지의 경사면과 체결 순서, 인접 카드 상태를 결정해야 최종 삽입을 검토할 수 있다.

## 질량 추정의 근거

원본 STEP 솔리드에 Open CASCADE의 `BRepGProp.VolumeProperties`를 적용했다. 두 부품의 도면에 기재된 6061-T6 재질을 균질한 2.700 g/cm³로 가정하고, 모델에 없는 나사산이나 표면처리의 영향은 생략했다. 질량은 추정치이며 실물 계측값은 없다.

| 부품 | 부피 (mm³) | 추정 질량 (g) | 원본 STEP 기준 무게중심 (mm) |
|---|---:|---:|---|
| Inhibit Pin | 306.405 | 0.8273 | (0, 10.4792, 0) |
| Card Wedge | 768.811 | 2.0758 | (0, 0.4645, 0.9369) |

외곽 중심 기준으로 핀의 무게중심은 축 끝 쪽으로 0.1792, 웨지는 Y 방향 +0.4645와 Z 방향 −0.0631만큼 이동한다. 실제 미끄러짐과 파지 안정성은 접촉 물성과 이동 가속도에 따라 달라진다.
