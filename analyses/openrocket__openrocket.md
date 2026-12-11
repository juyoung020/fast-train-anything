# openrocket/openrocket

- 커밋 `e91a3a29`, Java, 별 3.3k. 모형 로켓 공력(Barrowman)·6자유도 궤적 시뮬.
- relevance: partial — GPU·배치 없음. CPU 단일 궤적 + 스레드 풀 몬테카를로 + 병렬 패턴 탐색 최적화.

## 속도 주장
| 주장 | 출처 |
|---|---|
| 없음 | — |

## 기법
### 1. 다중 기준 적응 dt (`multi-criteria-adaptive-dt`)
- 병목: 고정 작은 dt면 스텝 수 과다, 큰 dt면 자세가 발산.
- 위치: `AbstractRKSimulationStepper.computeTimeStep` — 사용자 dt, 이벤트까지 남은 시간, 피치각 변화 상한/피치율, 롤 각 상한/롤율, 각가속 기반 상한, 직전 dt×1.5 중 최솟값. 레일 위에선 dt/5, 레일 길이/속도/10.
- 함정: 오차 추정 없는 휴리스틱. 배치 GPU로 옮기면 개체별 dt 차이가 분기·꼬리 지연.
- 학습에 쓰는 법: CPU 단일 환경이면 물리 상한 dt로 스텝 수 절감, 배치 RL은 고정 dt.

### 2. 이벤트 경계 맞춤 (`event-aligned-step-clamp`)
- `BasicEventSimulationEngine`이 이벤트 큐의 다음 이벤트까지를 `maxStepTime`으로 넘기고, dt/20 안이면 그 시각으로 스냅.

### 3. RK6 고정 계수 (Mechee & Rajihy 2017)
- `RK6SimulationStepper.step` — 7단계, 단계 상태는 `status.clone()` + 가변 좌표 `addScaled` 체인. 자세는 k마다 쿼터니언 회전을 순차 곱(근사).

### 4. 재사용 임시 객체 (`scratch-object-reuse`), 수정 ID 캐시 무효화 (`modid-cache-invalidation`)
- `mutableCoordA/B/C`; `checkCache`가 로켓 aeroModID/treeModID 변경 시만 캐시 비움.

### 5. 표 보간 계산기 (`table-interp-search`)
- `LookupTableDragCalculator` — Mach×AoA CSV에서 CD 한 번 보간, 부품별 계산 생략.

### 6. 몬테카를로 스레드 풀 (`seeded-independent-run-pool`)
```java
completionService.submit(() -> runTrajectory(source, sample));
Simulation simulation = source.duplicateForIndependentSimulation();
options.setRandomSeed(sample.getSimulationSeed());
results.set(result.sample().getRunNumber() - 1, result);
```
- 완료 순 수집 → 실행 순 복원, 표본별 시드 → 병렬이어도 재현 가능. 스레드 안전하지 않은 확장은 `isMonteCarloSafe`로 거부.

### 7. 투기적 병렬 최적화 (`speculative-parallel-eval-cancel`, `golden-section-1d`)
- `ParallelExecutorCache`: 점→Future 맵 + 값 캐시, `abort`는 끝난 건 캐시에 넣고 나머지 cancel.
- `MultidirectionalSearchOptimizer`: 반사·확장·좌표 탐색을 동시에 던지고 반사 성공 시 나머지 취소(단, 확장·좌표 탐색 플래그는 false 고정).

## 검증·측정
- `RungeKuttaSimulationStepperTest`: 해석해(등가속), **관측 수렴 차수 ≥ 최소 차수**, RK4≈RK6(1e-6).
- 성능 벤치 없음.

## 반면교사
- RK 단계마다 객체 clone·불변 좌표 생성 — 가변 버퍼 도입이 반쪽.
- 자세를 k별 회전 순차 곱으로 합성 — 고차 RK 차수가 자세엔 보장 안 될 수 있음(추정).

## 출처
- https://github.com/openrocket/openrocket/blob/e91a3a29f004c9a56726038ccfac1aec56df2885/core/src/main/java/info/openrocket/core/simulation/AbstractRKSimulationStepper.java
- https://github.com/openrocket/openrocket/blob/e91a3a29f004c9a56726038ccfac1aec56df2885/core/src/main/java/info/openrocket/core/simulation/RK6SimulationStepper.java
- https://github.com/openrocket/openrocket/blob/e91a3a29f004c9a56726038ccfac1aec56df2885/core/src/main/java/info/openrocket/core/simulation/BasicEventSimulationEngine.java
- https://github.com/openrocket/openrocket/blob/e91a3a29f004c9a56726038ccfac1aec56df2885/core/src/main/java/info/openrocket/core/simulation/montecarlo/MonteCarloSimulationRunner.java
- https://github.com/openrocket/openrocket/blob/e91a3a29f004c9a56726038ccfac1aec56df2885/core/src/main/java/info/openrocket/core/optimization/general/ParallelExecutorCache.java
- https://github.com/openrocket/openrocket/blob/e91a3a29f004c9a56726038ccfac1aec56df2885/core/src/main/java/info/openrocket/core/optimization/general/multidim/MultidirectionalSearchOptimizer.java
- https://github.com/openrocket/openrocket/blob/e91a3a29f004c9a56726038ccfac1aec56df2885/core/src/main/java/info/openrocket/core/aerodynamics/AbstractAerodynamicCalculator.java
- https://github.com/openrocket/openrocket/blob/e91a3a29f004c9a56726038ccfac1aec56df2885/core/src/test/java/info/openrocket/core/simulation/RungeKuttaSimulationStepperTest.java
