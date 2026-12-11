# idaholab/moose

## 개요
INL 의 다중물리 FEM 프레임워크다. 고속화 관점에서 볼 곳은 세 군데다.
- 새 Kokkos GPU 백엔드
- MultiApp 고정점 반복 가속
- PerfGraph 계측

## 속도 주장
조사한 범위에는 수치로 된 성능 주장이 없다.

## 기법
- **host-type-erasure-device-static-dispatch** (`KokkosDispatcher.h`)
  - `DispatcherBase` 의 가상 함수 `parallelFor` 는 호스트에서만 호출된다.
  - 장치 쪽 functor 는 구체 타입으로 정적 호출된다. 그래서 GPU 안에서는 가상 호출이 없다.
- **flattened-multidim-thread-index** (`KokkosThread.h`)
  - 1차원 스레드 id 를 `(tid / _strides[dim]) % _dims[dim]` 로 다차원 인덱스로 바꾼다.
- **atomic-scatter-residual-assembly** (`KokkosResidualObject.h`)
  - 요소별 잔차와 행렬 기여를 `Kokkos::atomic_add` 로 전역 벡터·행렬에 누적한다.
  - 함정: 원자 연산 경합.
- **secant-steffensen-fixed-point-acceleration**
  - `SecantSolve.C` 와 `SteffensenSolve.C` 가 이전 두 반복값(`xn_m1`, `fxn_m1` 태그)으로 피카르 반복을 가속한다.
- **live-scoped-perf-graph**
  - `PerfGraph.C` 에 실시간 출력 기능이 있다. 기본 기준은 5 s 다.

## 검증·측정
TestHarness 가 골드 exodiff 와 비교한다.

## 학습에 쓰는 법
- 여러 모듈을 GPU 로 옮길 때는 장치 가상 호출을 피한다.
- 다중 축 작업은 평탄화해서 발사한다.
- 결합 시뮬의 고정점 반복은 Secant 로 가속한다.

## 출처
- https://github.com/idaholab/moose/blob/ba2b5172d838898da94151003df28554b1280467/framework/include/kokkos/base/KokkosDispatcher.h
- https://github.com/idaholab/moose/blob/ba2b5172d838898da94151003df28554b1280467/framework/include/kokkos/base/KokkosThread.h
- https://github.com/idaholab/moose/blob/ba2b5172d838898da94151003df28554b1280467/framework/include/kokkos/base/KokkosResidualObject.h
- https://github.com/idaholab/moose/blob/ba2b5172d838898da94151003df28554b1280467/framework/src/executioners/SecantSolve.C
- https://github.com/idaholab/moose/blob/ba2b5172d838898da94151003df28554b1280467/framework/src/utils/PerfGraph.C
