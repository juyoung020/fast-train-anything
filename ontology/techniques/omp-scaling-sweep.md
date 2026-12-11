# OMP_NUM_THREADS 별 하위 프로세스로 실제 병렬 이득 분리 (`omp-scaling-sweep`)

- 분류: `diagnose`
- 병목: `load-imbalance`, `measurement-error`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [radarsimx/radarsimpy](../../analyses/radarsimx__radarsimpy.md)

- 근거: [benchmarks/bench_sbr.py · --omp-scaling 1 2 4 16](https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/benchmarks/bench_sbr.py)
- 학습에 쓰는 법: CPU 환경 병렬의 실제 스케일링을 스레드 수 스윕으로 확인(spin 시간 착시 제거)

