# 로봇 모델 출처와 변환

저장소 루트에서 `python tools/fetch_assets.py`를 실행하면 지정한 커밋의 원본과 라이선스를 `assets/vendor/`에 받는다. 이 디렉터리는 Git 추적에서 제외한다. 커밋 정보는 `vendor/revisions.txt`에 남긴다. 원본이 손상됐다면 해당 파일을 지우고 다시 실행한다.

## Doosan A0912

[Doosan Robotics의 dsr_description2](https://github.com/DoosanRobotics/doosan-robot2/tree/8a17c43590f30ed21b229fa9beb0047e66def641/dsr_description2) · Copyright 2025 Doosan Robotics Inc. · [Apache License 2.0](https://github.com/DoosanRobotics/doosan-robot2/blob/8a17c43590f30ed21b229fa9beb0047e66def641/LICENSE) · 로컬 사본 `vendor/a0912/LICENSE`

- 원본 `a0912.urdf`와 시각용·충돌용 COLLADA 파일을 보존한다. URDF의 `package://dsr_description2/` 경로는 로컬 `vendor/a0912/`에 대응한다.
- 각 DAE에서 장면 변환과 URDF 배율을 적용한 정점, 법선, 삼각형을 추출해 `vendor/a0912/{visual,collision}/`에 원본과 같은 이름의 OBJ로 저장한다. OBJ의 길이 단위가 이미 미터이므로 MuJoCo에서 배율 1을 사용한다. 색상은 시뮬레이션에서 지정한다.

## Robotiq 2F-85

[MuJoCo Menagerie의 robotiq_2f85](https://github.com/google-deepmind/mujoco_menagerie/tree/c78175e250ba36b0c131b8886bdce64eb77bb22a/robotiq_2f85) · Copyright (c) 2013, ROS-Industrial · [BSD 2-Clause](https://github.com/google-deepmind/mujoco_menagerie/blob/c78175e250ba36b0c131b8886bdce64eb77bb22a/robotiq_2f85/LICENSE) · 로컬 사본 `vendor/robotiq_2f85/LICENSE`

원본 `2f85.xml`과 참조하는 STL 8개를 그대로 저장한다. 그리퍼의 단위 변환은 원본 MJCF에서 적용한다. 에셋을 별도로 배포할 때는 원본 라이선스와 저작권 고지, 변경 내역을 함께 제공한다.
