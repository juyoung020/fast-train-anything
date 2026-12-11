# MPI 랭크별 무작위 초기 표본 다중 시작 후 최선 수집 (`mpi-multistart-best-of`)

- 분류: `cpu-parallel`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [nasa/SROMPy](../../analyses/nasa__SROMPy.md)

- 근거: [SROMPy/optimize/Optimizer.py · __run_optimization_loop (np.random.seed(self.cpu_rank), num_test_samples_per_cpu, gather best)](https://github.com/nasa/SROMPy/blob/23496163d4f7eae4a09491c93165f3843f73c8ea/SROMPy/optimize/Optimizer.py)
- 학습에 쓰는 법: 비볼록 최적화(정책 초기화·HPO)는 작업자마다 다른 시드로 다중 시작하고 최선만 모은다.
- 함정: 랭크 번호를 시드로 써 재현 가능하지만 랭크 수가 바뀌면 결과가 바뀜

