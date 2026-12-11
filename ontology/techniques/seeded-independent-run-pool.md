# 시드 고정 독립 실행을 스레드 풀로 (`seeded-independent-run-pool`)

- 분류: `cpu-parallel`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: MPI 로 입력 케이스당 코어 하나 / 시드 고정 독립 실행을 스레드 풀로

## 사례

### [PsuAeroacoustics/OpenCOPTER](../../analyses/PsuAeroacoustics__OpenCOPTER.md)

- 근거: [README.md · OC Fly can be run in parallel using MPI, running one input case per provided core.](https://github.com/PsuAeroacoustics/OpenCOPTER/blob/063a14246b3e583795266ac7efb0932ced62b53e/README.md), [oc_fly/source/simulate_aircraft.py · simulate_aircraft](https://github.com/PsuAeroacoustics/OpenCOPTER/blob/063a14246b3e583795266ac7efb0932ced62b53e/oc_fly/source/simulate_aircraft.py)
- 학습에 쓰는 법: 파라미터 스윕·데이터셋 생성은 케이스 단위 병렬이 가장 단순하고 확장성이 좋다.

### [openrocket/openrocket](../../analyses/openrocket__openrocket.md)

- 근거: [core/src/main/java/info/openrocket/core/simulation/montecarlo/MonteCarloSimulationRunner.java · simulateAll / runTrajectory / applySampledOptions](https://github.com/openrocket/openrocket/blob/e91a3a29f004c9a56726038ccfac1aec56df2885/core/src/main/java/info/openrocket/core/simulation/montecarlo/MonteCarloSimulationRunner.java)
- 학습에 쓰는 법: 평가 롤아웃을 표본별 시드·독립 복제로 풀에 던지고 완료 순 수집 후 원래 순서로 되돌리면 병렬이어도 재현 가능.
- 함정: 확장 플러그인이 스레드 안전하지 않으면 isMonteCarloSafe 검사로 거부 — 공유 상태가 있으면 병렬이 결과를 바꾼다

```
completionService.submit(() -> runTrajectory(source, sample));
...
Simulation simulation = source.duplicateForIndependentSimulation();
options.setRandomSeedFixed(true);
options.setRandomSeed(sample.getSimulationSeed());
results.set(result.sample().getRunNumber() - 1, result);  // 완료 순 수집, 실행 순 복원
```

