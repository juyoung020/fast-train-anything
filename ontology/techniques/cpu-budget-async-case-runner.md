# asyncio Condition 으로 CPU 예산 안에서 케이스 동시 실행 (`cpu-budget-async-case-runner`)

- 분류: `scheduling-batching`
- 병목: `load-imbalance`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [gerlero/foamlib](../../analyses/gerlero__foamlib.md)

- 근거: [src/foamlib/_cases/async_.py · AsyncFoamCase.max_cpus, _cpus_cond, _cpus, run_all](https://github.com/gerlero/foamlib/blob/7d082beaead1883a0be73e83a19f2b388add3d03/src/foamlib/_cases/async_.py)
- 학습에 쓰는 법: 시뮬 기반 HPO·설계 스윕에서 케이스마다 필요한 코어 수를 예약해 머신을 꽉 채우되 과다 구독을 막는다.
- 함정: 병렬 분해(decomposePar) 케이스는 여러 CPU 를 예약 — 예약 수가 max_cpus 를 넘지 않게 대기

