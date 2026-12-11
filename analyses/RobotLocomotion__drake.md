# RobotLocomotion/drake

- 커밋 `b7e43564`, C++/Python, BSD-3. 로보틱스 모델링·시뮬·최적화 툴박스.
- relevance: partial. CPU 중심이고 수치 속도 주장은 없지만, 접촉 솔버·스레드·할당 관리 패턴이 학습용 시뮬에 그대로 쓸 만하다.

## 속도 주장 표
| 주장 | 출처 | 비고 |
|---|---|---|
| 없음 | — | 벤치 결과는 "같은 기계끼리만 비교"하라고 README 에 적혀 있고, 저장된 수치는 없다 |

## 기법
1. **SAP 접촉 솔버** (`sap-newton-exact-line-search`): 볼록 뉴턴, 선탐색은 백트래킹이나 정확 탐색(실패하면 이분법). k=0 에서 이미 수렴이면 분해하지 않는다.
2. **음함수 기울기** (`implicit-diff-reuse-factorization`, `factor-apply-split`): AutoDiff 입력도 double 로 푼다. 그다음 H·∂v/∂θ = −∂m/∂θ 를 이미 캐시된 헤시안 분해로 한 번 더 푼다. 반복 횟수와 무관한 비용.
3. **스레드 과다 구독 방지** (`thread-count-env-cap`): DRAKE_NUM_THREADS → OMP_NUM_THREADS → hardware_concurrency 상한. 테스트 기본값은 1이다.
4. **락 없는 스레드별 작업공간** (`per-thread-model-data-pool`):
```cpp
if (!context_pool[thread_num]) context_pool[thread_num] = context.Clone();
StaticParallelForIndexLoop(DegreeOfParallelism(num_threads), 0, num_evals, calc, ParallelForBackend::BEST_AVAILABLE);
```
5. **몬테카를로 동시 실행 상한** (`future-pool-throttled-montecarlo`): future 를 num_threads 개까지만 띄우고 1 ms 간격으로 완료 여부를 폴링.
6. **의존성 추적 캐시** (`dependency-tracked-cache`, `lazy-auxiliary-compute`): out_of_date 플래그 + serial 번호. 상류가 바뀌면 하류만 무효화한다.
7. **할당 0 테스트** (`allocation-budget-test`): `LimitMalloc({.max_num_allocations = 0})` 안에서 `AdvanceTo` 실행.

## 검증·측정
- `tools/performance/benchmark_tool.py`: cpupower 거버너 설정, intel no_turbo, CPU 친화도 고정 (`bench-record-provenance`).
- `fixture_memory_yes.cc`: mallinfo2 기반으로 벤치마다 할당 횟수·바이트를 함께 보고 (`malloc-counting-benchmark`).
- `hydroelastic_clutter`: 코드로 생성한 장면에서 접촉 질의와 SAP 한 스텝을 분리해 계측.

## 반면교사
- 벤치 결과에 git 해시·플랫폼 정보를 아직 남기지 않는다(README 에서 직접 인정).
- 할당 시점이 구현 세부에 민감하다. init 이벤트를 선언하면 오히려 할당이 줄어드는 사례가 있다(#14543).

## 출처
- https://github.com/RobotLocomotion/drake/blob/b7e435642eec13fdfa17b15b1c892ede74df4c6b/multibody/contact_solvers/sap/sap_solver.cc
- https://github.com/RobotLocomotion/drake/blob/b7e435642eec13fdfa17b15b1c892ede74df4c6b/common/parallelism.h
- https://github.com/RobotLocomotion/drake/blob/b7e435642eec13fdfa17b15b1c892ede74df4c6b/systems/analysis/batch_eval.cc
- https://github.com/RobotLocomotion/drake/blob/b7e435642eec13fdfa17b15b1c892ede74df4c6b/systems/analysis/monte_carlo.cc
- https://github.com/RobotLocomotion/drake/blob/b7e435642eec13fdfa17b15b1c892ede74df4c6b/systems/framework/cache.h
- https://github.com/RobotLocomotion/drake/blob/b7e435642eec13fdfa17b15b1c892ede74df4c6b/systems/analysis/test/simulator_limit_malloc_test.cc
- https://github.com/RobotLocomotion/drake/blob/b7e435642eec13fdfa17b15b1c892ede74df4c6b/tools/performance/benchmark_tool.py
- https://github.com/RobotLocomotion/drake/blob/b7e435642eec13fdfa17b15b1c892ede74df4c6b/tools/performance/fixture_memory_yes.cc
- https://github.com/RobotLocomotion/drake/blob/b7e435642eec13fdfa17b15b1c892ede74df4c6b/multibody/benchmarking/README.md
