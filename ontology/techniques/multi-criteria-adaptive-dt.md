# 물리 한계 여러 개의 최솟값으로 dt 고르기 (`multi-criteria-adaptive-dt`)

- 분류: `convergence-control`
- 병목: `iteration-count`, `numerical-drift`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [openrocket/openrocket](../../analyses/openrocket__openrocket.md)

- 근거: [core/src/main/java/info/openrocket/core/simulation/AbstractRKSimulationStepper.java · computeTimeStep](https://github.com/openrocket/openrocket/blob/e91a3a29f004c9a56726038ccfac1aec56df2885/core/src/main/java/info/openrocket/core/simulation/AbstractRKSimulationStepper.java)
- 학습에 쓰는 법: CPU 단일 궤적 시뮬에서 한 스텝 각도 변화 상한 등 물리 상한을 dt로 바꾸면 고정 작은 dt보다 스텝 수가 준다. 배치 RL에서는 fixed-step-integration이 낫다.
- 함정: 오차 추정(임베디드 RK) 없이 물리량 휴리스틱으로만 dt를 고르므로 정확도 보장이 아님
- 함정: 개체마다 dt가 달라 GPU 배치로 옮기면 분기·꼬리 지연이 생김

```
dt[2] = maxAngleStep / store.lateralPitchRate;
dt[3] = Math.abs(MAX_ROLL_STEP_ANGLE / rollRate);
dt[4] = Math.abs(MAX_ROLL_RATE_CHANGE / rotAccel.getZ());
dt[7] = 1.5 * store.timeStep;   // 한 번에 1.5배 이상 키우지 않음
if (Math.abs(maxTimeStep - timeStep) < minTimeStep) timeStep = maxTimeStep;
```

