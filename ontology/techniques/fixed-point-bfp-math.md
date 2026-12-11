# 물리량별 소수 비트(FRAC) 정한 int32 고정소수점(BFP) 연산 (`fixed-point-bfp-math`)

- 분류: `precision`
- 병목: `instruction-throughput`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [paparazzi/paparazzi](../../analyses/paparazzi__paparazzi.md)

- 근거: [sw/airborne/math/pprz_algebra_int.h · INT32_POS_FRAC / INT32_QUAT_FRAC / INT32_ANGLE_FRAC](https://github.com/paparazzi/paparazzi/blob/ce78ac50bb9aeddd46d1895672ca706d53cc5207/sw/airborne/math/pprz_algebra_int.h)
- 학습에 쓰는 법: FPU 없는 MCU 배포용 정책·필터를 만들 때 학습 쪽 시뮬과 같은 고정소수점 경로로 검증해야 배포 격차가 없다
- 함정: 물리량마다 범위·정밀도 설계가 필요하고 오버플로 위험

