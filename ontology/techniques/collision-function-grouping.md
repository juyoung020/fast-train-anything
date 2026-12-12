# geom 쌍을 (유형1, 유형2, 메시 크기 등) 키로 묶어 충돌 함수별로 vmap (`collision-function-grouping`)

- 분류: `contact-collision`
- 병목: `branch-divergence`, `memory-capacity`, `recompilation`
- 사용 저장소: 1개

다른 이름: geom 쌍을 (유형1, 유형2, 메시 크기 등) 키로 묶어 충돌 함수별로 vmap, 함수별 접촉 수 상한(max_contact_points·max_geom_pairs)

## 사례

### [google-deepmind/mujoco](../../analyses/google-deepmind__mujoco.md)

- 근거: [mjx/mujoco/mjx/_src/collision_driver.py · _geom_groups](https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/mjx/mujoco/mjx/_src/collision_driver.py), [mjx/mujoco/mjx/_src/collision_driver.py · make_condim](https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/mjx/mujoco/mjx/_src/collision_driver.py)
- 학습에 쓰는 법: 충돌 쌍 종류가 섞인 장면에서 분기 없이 종류별 배치, 상한으로 정적 shape
- 함정: 상한을 넘는 쌍·접촉은 잘림, 큰 메시 SAT 은 느림(볼록 메시 약 32점 이하 권장, 씨앗 메모)

