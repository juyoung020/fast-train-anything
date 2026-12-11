# 성능 테스트가 스레드 1..가상 코어 수 전부를 자동으로 돌려 steps/s 를 CSV 로 — 확장성 곡선 (`thread-count-scaling-sweep`)

- 분류: `measurement`
- 병목: `load-imbalance`, `measurement-error`, `thread-oversubscription`
- 사용 저장소: 2개

다른 이름: OMP_NUM_THREADS 별 하위 프로세스로 실제 병렬 이득 분리 / 성능 테스트가 스레드 1..가상 코어 수 전부를 자동으로 돌려 steps/s 를 CSV 로 — 확장성 곡선

## 사례

### [jrouwe/JoltPhysics](../../analyses/jrouwe__JoltPhysics.md)

- 근거: [Docs/PerformanceTest.md · -t=[num] (By default it will test 1 .. number of virtual processors)](https://github.com/jrouwe/JoltPhysics/blob/6c9f691d604c3395d2da896122f03f0b195684dd/Docs/PerformanceTest.md)
- 학습에 쓰는 법: CPU 환경 워커 수를 감이 아니라 확장성 곡선으로 정함

### [radarsimx/radarsimpy](../../analyses/radarsimx__radarsimpy.md)

- 근거: [benchmarks/bench_sbr.py · --omp-scaling 1 2 4 16](https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/benchmarks/bench_sbr.py)
- 학습에 쓰는 법: CPU 환경 병렬의 실제 스케일링을 스레드 수 스윕으로 확인(spin 시간 착시 제거)

