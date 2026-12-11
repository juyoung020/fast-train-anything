# Simple-Robotics/aligator

commit `124457545837ca2e7647a88e4e238bd7c11abc5f` · BSD-2 · C++ · relevance: core

## 개요
제약 궤적 최적화 라이브러리. ProxDDP(근위 증강 라그랑지안 DDP)와 FDDP. 선형화된 LQ 부분문제를 `gar/` 모듈(근위 Riccati, 밀집 Riccati, 시간축 병렬 Riccati)로 푼다. pinocchio 기반 동역학.

## 속도 주장
저장소 안 수치 없음. README는 aligator-bench(ALTRO·Ipopt 비교) 저장소와 RSS 2024 논문을 가리킨다.

## 기법
### 1. 근위 Riccati 재귀 (riccati-structure)
`include/aligator/gar/proximal-riccati.hxx`, `riccati-kernel.hxx` `backwardImpl`. 등식 제약을 근위 항 mueq로 정규화해 블록이 항상 가역.

### 2. 시간축 병렬 condensing (time-parallel-condensing)
`include/aligator/gar/parallel-solver.hxx`:
```cpp
constexpr workrange_t get_work(uint horz, uint thread_id, uint num_threads) {
  uint start = thread_id * (horz + 1) / num_threads; ...}
#pragma omp parallel num_threads(numThreads_)
{ ... Kernel::backwardImpl(stview, mueq, dtview); }
symmetricBlockTridiagSolve<ArMat>(sub, diag, super, kkt_sol_view, ldlt);
```
각 스레드가 구간을 가치함수로 condensing → 구간 경계 변수의 블록 삼중대각 시스템을 LDL로 한 번에 풀고 → 병렬 forward. 켜려면 `rollout_type=LINEAR`, `linear_solver_choice=PARALLEL`, `setNumThreads`.

### 3. 블록 삼중대각 반복 정제 (block-tridiag-iterative-refinement, 새 기법)
같은 파일, 잔차 `blockTridiagMatMul` → 무한노름 ≤ `condensedThreshold` 면 종료, 아니면 기존 분해로 보정 `blockTridiagRefinementStep`.

### 4. 아레나 할당 + no-malloc 구역 (arena-allocator-no-malloc-hotpath, 새 기법)
`ArenaMatrix`(다형 할당자 위 Eigen::Map), `mimalloc_resource`, `ALIGATOR_NOMALLOC_SCOPED` 를 forward/backward 첫 줄에. `tests/nomalloc.cpp` 가 매크로 동작을 검사. 벤치에도 할당자 유무(alloc 인자) 비교가 있다.

### 5. BCL 허용오차·벌점 스케줄 (bcl-tolerance-schedule, 새 기법)
`solver-proxddp.hxx` `run`: 원시 실현가능성 성공 시 허용오차 조임, 실패 시 벌점 μ 축소, 하한 도달 시 초기화.

### 6. 비단조 선탐색·필터 (nonmonotone-linesearch, 새 기법)
`linesearch-nonmonotone.hpp` 이동평균 기준 Armijo, `filter.txx`.

### 7. MPC 웜스타트 (solver-warm-start)
`utils/mpc-util.hpp` `rotate_vec_left`, `TrajOptProblem::replaceStageCircular`.

### 8. 스레드 배치 (pin-threads-same-core-type)
`doc/advanced-user-guide.md`: `OMP_PLACES="cores(n)"`, `OMP_DISPLAY_AFFINITY`, P코어만 쓰기.

## 검증·측정
- `tests/gar/parallel.cpp`: 병렬 해 KKT 잔차 ≤ EPS/TOL, 참조 해 대조.
- `bench/gar-riccati.cpp`: nx=36, nu=12, N=2^e, 직렬/밀집/병렬 2·3·4·6 스레드 × 할당자 유무. Tracy 존 내장.

## 반면교사
- 짧은 지평선에서 병렬 condensing은 손해.

## 출처
- https://github.com/Simple-Robotics/aligator/blob/124457545837ca2e7647a88e4e238bd7c11abc5f/include/aligator/gar/parallel-solver.hxx
- https://github.com/Simple-Robotics/aligator/blob/124457545837ca2e7647a88e4e238bd7c11abc5f/include/aligator/solvers/proxddp/solver-proxddp.hxx
- https://github.com/Simple-Robotics/aligator/blob/124457545837ca2e7647a88e4e238bd7c11abc5f/include/aligator/core/arena-matrix.hpp
- https://github.com/Simple-Robotics/aligator/blob/124457545837ca2e7647a88e4e238bd7c11abc5f/tests/nomalloc.cpp
- https://github.com/Simple-Robotics/aligator/blob/124457545837ca2e7647a88e4e238bd7c11abc5f/doc/advanced-user-guide.md
- https://github.com/Simple-Robotics/aligator/blob/124457545837ca2e7647a88e4e238bd7c11abc5f/bench/gar-riccati.cpp
