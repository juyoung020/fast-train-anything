# 병렬 벤치는 같은 코어 종류(P/E)에, 코어당 스레드 1개로 고정 (`pin-threads-same-core-type`)

- 분류: `measurement`
- 병목: `load-imbalance`, `measurement-error`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: OMP_PLACES로 P코어에만 스레드 배치 / 병렬 벤치는 같은 코어 종류(P/E)에, 코어당 스레드 1개로 고정

## 사례

### [Simple-Robotics/aligator](../../analyses/Simple-Robotics__aligator.md)

- 근거: [doc/advanced-user-guide.md · Using only performance cores (Intel performance hybrid architectures)](https://github.com/Simple-Robotics/aligator/blob/124457545837ca2e7647a88e4e238bd7c11abc5f/doc/advanced-user-guide.md)
- 학습에 쓰는 법: CPU 병렬 학습·시뮬은 OMP_PLACES/affinity로 같은 성능 코어에 고정한다
- 함정: E코어에 스레드가 올라가면 병렬 구간이 가장 느린 스레드에 묶인다

### [stack-of-tasks/pinocchio](../../analyses/stack-of-tasks__pinocchio.md)

- 근거: [benchmark/README.md · ## Parallel benchmarks](https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/benchmark/README.md), [benchmark/timings-parallel.cpp · ->UseRealTime()](https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/benchmark/timings-parallel.cpp)
- 학습에 쓰는 법: CPU 병렬 환경 처리량을 잴 때 lscpu로 코어 종류를 확인하고 같은 종류에만 고정해야 분산이 작고 비교가 공정하다
- 함정: 하이브리드 CPU(i9 P/E 코어)에서 E 코어에 스레드가 올라가면 결과가 틀어진다

