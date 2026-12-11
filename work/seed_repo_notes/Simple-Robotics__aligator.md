# Simple-Robotics/aligator

- 분야: 궤적 최적화 ProxDDP·FDDP / C++

## 속도 주장
- 수치 표 없음, 그림만. 벤치: `bench/gar-riccati.cpp`, `bench/croc-talos-arm.cpp`, 별도 저장소 aligator-bench(ALTRO·Ipopt 대비, SOLO-12·UR10)

## 속도를 낸 방법
- 근위 Riccati 재귀 (`include/aligator/gar/proximal-riccati.hxx`)
- **시간축 병렬 condensing** (`include/aligator/gar/parallel-solver.hpp`): 시간 구간을 나눠 각각 가치함수로 condensing → 블록 삼중대각 시스템 LDL → OpenMP
- OMP_PLACES 등 스레드 배치 필수 (`doc/advanced-user-guide.md`), 지평선이 짧으면 손해
