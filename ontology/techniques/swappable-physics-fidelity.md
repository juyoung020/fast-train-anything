# 같은 장면에서 물리 백엔드(fast_physics·JSBSim·MATLAB·nonphysics·Unreal)를 설정으로 교체 (`swappable-physics-fidelity`)

- 분류: `model-reduction`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [iamaisim/ProjectAirSim](../../analyses/iamaisim__ProjectAirSim.md)

- 근거: [physics/include/base_physics.hpp · BasePhysicsModel](https://github.com/iamaisim/ProjectAirSim/blob/ae986603f3df84e3fba387fbd5c96c5a0a839163/physics/include/base_physics.hpp), [physics/src/fast_physics.cpp · FastPhysicsModel::StepPhysicsBody](https://github.com/iamaisim/ProjectAirSim/blob/ae986603f3df84e3fba387fbd5c96c5a0a839163/physics/src/fast_physics.cpp), [client/python/example_user_scripts/sim_config/robot_quadrotor_nonphysics.jsonc · (nonphysics 설정)](https://github.com/iamaisim/ProjectAirSim/blob/ae986603f3df84e3fba387fbd5c96c5a0a839163/client/python/example_user_scripts/sim_config/robot_quadrotor_nonphysics.jsonc)
- 학습에 쓰는 법: 초기 학습은 경량 물리·nonphysics로, 미세 조정은 고충실도 백엔드로(충실도 커리큘럼)
- 함정: fast_physics는 FP32 사다리꼴 적분 + 충돌은 침투 깊이만큼 위치 보정(단순 응답)

```
kin_no_collision.twist.linear = cur_kin.twist.linear +
    (cur_kin.accels.linear + kin_no_collision.accels.linear) * 0.5f * dt_sec;
```

