# 시간축 분할 병렬 (`time-parallel-condensing`)

- 분류: `linear-algebra`
- 병목: `algorithmic-complexity`, `load-imbalance`
- 사용 저장소: 1개

다른 이름: 시간 구간별 병렬 condensing 후 블록 삼중대각 시스템 LDL

## 사례

### [Simple-Robotics/aligator](../../analyses/Simple-Robotics__aligator.md)

- 근거: [include/aligator/gar/parallel-solver.hxx · ParallelRiccatiSolver::backward (get_work, symmetricBlockTridiagSolve)](https://github.com/Simple-Robotics/aligator/blob/124457545837ca2e7647a88e4e238bd7c11abc5f/include/aligator/gar/parallel-solver.hxx)
- 학습에 쓰는 법: 긴 지평선 MPC를 정책 교사·데이터 생성기로 쓸 때 시간축을 스레드로 쪼개 풀이 시간을 줄인다
- 함정: rollout_type=LINEAR, linear_solver_choice=PARALLEL을 함께 켜야 한다
- 함정: 지평선이 짧으면 condensing 오버헤드 때문에 손해(seed 메모)
- 함정: OMP_PLACES로 P코어에만 고정 필요

```
constexpr workrange_t get_work(uint horz, uint thread_id, uint num_threads) {
  uint start = thread_id * (horz + 1) / num_threads; ... }
#pragma omp parallel num_threads(numThreads_)
{ uint i = (uint)omp::get_thread_id(); ... Kernel::backwardImpl(stview, mueq, dtview); }
symmetricBlockTridiagSolve<ArMat>(sub, diag, super, kkt_sol_view, ldlt);
```

