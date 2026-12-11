# 제어기 내부 상태(필터·적응 이득 행렬)를 하나의 평탄 벡터로 두고 Eigen::Map 으로 행렬처럼 참조해 odeint 에 한 번에 넘김 (`flat-state-eigen-map`)

- 분류: `memory-layout`
- 병목: `memory-roundtrip`
- 사용 저장소: 1개

## 사례

### [andrealaffly/ACSL-flightstack](../../analyses/andrealaffly__ACSL-flightstack.md)

- 근거: [src/control/mrac/mrac.cpp · MRAC constructor (Eigen::Map references) / assignSystemToDxdt](https://github.com/andrealaffly/ACSL-flightstack/blob/8e90bea79aaec3d81aa659b01833116d90f6193d/src/control/mrac/mrac.cpp)
- 학습에 쓰는 법: 여러 행렬·벡터 상태를 연속 버퍼 하나로 묶어 적분기·직렬화·GPU 전송을 한 번에 처리.
- 함정: 인덱스 오프셋을 수동 관리 — 상태 추가 시 오류 위험

```
// Assign to elements [23:40] of 'dxdt' --> 'K_hat_x_dot_translational'
this->assignElementsToDxdt(this->csim_.K_hat_x_dot_translational, dxdt, current_index);
```

