# 여러 표현(쿼터니언·오일러·회전행렬, int/float)을 상태 비트로 관리해 요청 시에만 변환 (`lazy-representation-cache`)

- 분류: `memory-layout`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [paparazzi/paparazzi](../../analyses/paparazzi__paparazzi.md)

- 근거: [sw/airborne/math/pprz_orientation_conversion.h · OrientationReps.status / orientationSetQuat_i](https://github.com/paparazzi/paparazzi/blob/ce78ac50bb9aeddd46d1895672ca706d53cc5207/sw/airborne/math/pprz_orientation_conversion.h)
- 학습에 쓰는 법: CPU 환경에서 관측에 여러 자세 표현이 필요할 때 실제 요청된 것만 변환해 중복 삼각함수 계산을 줄인다
- 함정: GPU 일괄 처리에서는 개체마다 상태 비트가 달라 분기 발산을 만든다(추정)

```
When a getter is used to get a certain representation, the status bit is checked to see if
the current value is already available in the desired orientation representation.
If the desired representation is not available, it will be calculated.
When a setter is used ... all status bits are cleared, and only the status bit for the set representation is set.
```

