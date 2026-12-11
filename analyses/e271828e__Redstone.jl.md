# e271828e/Redstone.jl 분석

## 개요
연속 동역학, 다중주기 이산 동역학, 이벤트(root-finding)를 계층적 블록 그래프로 기술하고 빌드 시점에 평탄화·정적 컴파일하여 제로 할당으로 스텝을 실행하는 Julia 하이브리드 시뮬레이션 프레임워크. 주로 항공기 GNC를 겨냥하지만 구조는 범용이며, Julia 컴파일러의 추론·탈출 분석·GC 장벽 특성을 극한까지 다룬 성능 공학 사례가 풍부하다. relevance: core.

## 속도 주장
| 벤치마크 (Apple M4, Julia 1.13.4, FP64) | PathSim 0.33 | Redstone.jl | 배수 | 출처 |
|---|---:|---:|---:|---|
| 100개 피드백 루프 (300 컴포넌트, RK4, 1 ms, 로그 off) | 2300 µs/step | 1.6 µs/step | 1400x | `design/reports/20261210_pathsim_comparison/report.md` |
| 10개 피드백 루프 (RK4, 1 ms) | 250 µs/step | 0.32 µs/step | 780x | 동일 |
| 1개 피드백 루프 (RK4, 1 ms) | 36 µs/step | 0.21 µs/step | 170x | 동일 |
| 열방정식 n=400 (RK4) | 30 µs/step | 1.3 µs/step | 23x | 동일 |
| 강성 Robertson 10,000 s (명시 BS3 vs 암시적) | 0.07 s | 5.5 s | 1/80x | 동일 |

## 기법
- **타입별 평탄 셀 저장소 (`per-eltype-cell-store`)**: `src/store.jl`의 `StoreBundle`/`CellStore{T}`가 이종 포트 타입을 리프 원소 타입별 연속 `Vector{T}`로 평탄화한다. `CellAddr{P,K}`는 포트 타입만 타입 파라미터로 두고 버퍼 오프셋(`NTuple{K,Int}`)은 필드로 저장해 동일 컴포넌트 다수 인스턴스가 하나의 컴파일 본문을 공유한다.
- **청크 튜플 워크 + `@noinline` 장벽 (`chunked-unrolled-tuple-walk`)**: `src/executor.jl`의 `mutable struct Chunk`와 `src/store.jl`의 `_unrolled`가 스케줄을 청크 단위 정적 튜플로 묶고 `@generated`로 일괄 전개한다. `Base.tail` 재귀가 32 원소 이상에서 타입 추론이 깨지는 문제를 우회하며, `Chunk`를 `mutable`로 두어 `@noinline` 경계에서 값 복사 대신 포인터 1개만 넘긴다.
- **이원화 ZOH 워크 (`two-arity-zoh-walk`)**: `src/executor.jl`에서 연속 내부 스테이지(0-인자)는 이산 엔트리 자체가 빠진 워크를 실행해 게이트 분기를 0으로 만들고, 경계(tick 인자)에서만 `Gated{E}` 엔트리에 `(tick - Φ) % D == 0` 검사를 수행한다.
- **탈출 분석 `@noinline` 장벽 (`escape-analysis-noinline-barrier`)**: `src/store.jl`의 `gather_input_barrier`로 필드 저장 전용 소비자의 입력 수집을 함수 경계 뒤에 숨겨 Julia 1.13 탈출 분석의 $O(N^3)$ 컴파일 시간 폭발(200-wide 40초)을 약 3 ns 런타임 비용(0 할당)으로 차단한다.
- **값형 실행 커서 (`enum-execution-cursor`)**: `src/executor.jl`의 `ExecutionCursor`가 함수 이름을 `Symbol` 대신 `@enum CursorFn::Int`로 저장해 GC 참조용 ordered atomic store 장벽을 없애고 LLVM이 인접 저장을 병합·제거하도록 유도한다.
- **코드 생성 시점 스키마 검증 (`compile-time-conformance-check`)**: `scatter_group!`, `_store_successor!`, `_merge_modes!`가 `@generated` 단계에서 필드 집합·타입 일치 여부를 판정해 정상 경로에 런타임 검사 비용이 남지 않는다.
- **사전 컴파일 워크로드 (`precompile-workload-warmup`)**: `src/precompile.jl`이 `PrecompileTools`로 RK4/BS3/트림/선형화/체크포인트 경로를 패키지 이미지에 구워 첫 실행 시간을 1.5초로 억제한다.
- **타입 제네릭 AD 선형화 (`type-generic-ad-friendly-rhs`)**: `src/stepper.jl`과 `src/linearize.jl`이 이산 셀을 동결한 채 연속 버퍼만 `ForwardDiff.Dual`로 시딩해 정확 야코비안을 구한다.
- **제로 할당 회귀 테스트 (`zero-alloc-regression-test`)**: `test/test_executor.jl`에서 최대 120개 청크·40개 이벤트 워크에 대해 `allocated_bytes(...) == 0`을 CI에서 단언한다.

## 검증·측정 방법
약 12,300개 단언과 99.4% 라인 커버리지(자체 감사 보고서), 입력 트레이스 기반 비트 동일 재생(`test/test_trace.jl`), 0 바이트 할당 카나리(`test/test_executor.jl`), PathSim과의 동일 오차(약 2e-12) 교차 벤치마크.

## 반면교사
- 리프 전개 방식의 한계로 단일 상태 배열이 512 원소를 넘으면 컴파일 시간이 급격히 증가해 대규모 PDE/격자 모델에는 부적합하다.
- 명시적 적분기만 지원해 강성(stiff) ODE에서는 암시적 적분기 대비 80배까지 느려진다.
- 실시간 데이터 플레인 스냅샷 발행(`publish!`)은 아직 힙 할당이 남아 있어 하드 리얼타임 GC 지터 위험이 있다.

## 출처
- https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/executor.jl
- https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/store.jl
- https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/stepper.jl
- https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/dataplane.jl
- https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/linearize.jl
- https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/precompile.jl
- https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/test/test_executor.jl
- https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/design/reports/20261210_pathsim_comparison/report.md
