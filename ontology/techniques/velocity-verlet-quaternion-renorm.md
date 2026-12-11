# 속도 Verlet(평균 가속) 적분 + 쿼터니언 재정규화 (`velocity-verlet-quaternion-renorm`)

- 분류: `integrator-solver`
- 병목: `numerical-drift`
- 사용 저장소: 1개

## 사례

### [microsoft/AirSim](../../analyses/microsoft__AirSim.md)

- 근거: [AirLib/include/physics/FastPhysicsEngine.hpp · getNextKinematicsNoCollision / computeNextPose](https://github.com/microsoft/AirSim/blob/1ca93f6f77e4e8a39b2b241c1fe2764da4d7dd41/AirLib/include/physics/FastPhysicsEngine.hpp)
- 학습에 쓰는 법: 저비용 강체 적분에서 2차 정확도와 자세 드리프트 억제를 함께 얻는 기본형.
- 함정: float(real_T) 사용

```
next.twist.linear = current.twist.linear + (current.accelerations.linear + next.accelerations.linear) * (0.5f * dt_real);
//re-normalize quaternion to avoid accumulating error
```

