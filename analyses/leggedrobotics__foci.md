# leggedrobotics/foci

## 개요
가우시안 스플랫 지도 위에서 궤적을 최적화하는 코드다. 충돌 비용을 Warp GPU 커널로 계산하고, CasADi Callback 을 거쳐 IPOPT 에 연결한다. 측정 근거가 주석에 남아 있어 GPU 축소에 관한 교훈이 선명하다.

## 속도 주장
| 항목 | 값 | 조건 |
|---|---|---|
| 원자 누적 대비 materialize+축소 | 약 19× | num_points=1, 장애물 약 57만 개 |
| FP64 누적기 | 기울기 실행 간 퍼짐 5.1e-6 → 1.5e-14 | 장애물 2e5 개, 몸체 점 7개 |

## 기법
- **materialize-then-reduce-over-atomics** (`kernel_jacobian_static`)
  - 이전 방식: 모든 스레드가 같은 주소로 `atomic_add` 했다.
  - 바꾼 방식: 스레드마다 (m,n) 고유 칸에 쓰고, `wp.utils.array_sum(axis=1)` 로 합친다.
  - 버퍼 크기는 점 1개에 6.5 MB, 점 25개에 160 MB 다. 버퍼가 더 커지면 원자 연산으로 돌아가지 말고 청크로 나누라고 적혀 있다.
- **fp64-accumulator-fp32-terms**
  - 항 계산은 FP32 로 하고 누적만 FP64 로 한다.
  - FP32 누적에서 생기는 5e-6 수준의 기울기 지터가 IPOPT 선탐색을 1e-3 허용오차 근처에서 정체시켰다.
- **hoist-invariant-precompute**: 정적 장애물에 대해서는 공분산 합성곱, det, inv 를 미리 계산해 올려 둔다.
- **gpu-kernel-in-solver-callback**: `BaseConvolutionFunctor`(cas.Callback) 가 GPU 커널을 IPOPT 에 연결한다.
- **minvo-hull-spline-constraints**: `problem.py` 에서 MINVO 볼록 껍질로 제약을 건다.

## 검증·측정
CHOMP, STOMP 와 비교하는 벤치(`src/benchmark`, `docs/results.csv`)가 있다.

## 반면교사
같은 주소로 원자 누적하는 이전 방식이 19배 느렸다.

## 학습에 쓰는 법
- GPU 에서 손실이나 보상을 집계할 때는 원자 연산 대신 중간 버퍼를 두고 축소한다.
- 결정적 최적화기에 넘기는 값은 FP64 로 누적한다.
- 바뀌지 않는 환경 상수는 리셋 때 한 번만 올린다.

## 출처
- https://github.com/leggedrobotics/foci/blob/0e38d7e253fd93650307457ca50270d76b497340/src/environment/convolution.py
- https://github.com/leggedrobotics/foci/blob/0e38d7e253fd93650307457ca50270d76b497340/src/optimization/solver.py
- https://github.com/leggedrobotics/foci/blob/0e38d7e253fd93650307457ca50270d76b497340/src/optimization/problem.py
