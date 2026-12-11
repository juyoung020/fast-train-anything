# 핫패스 함수 중앙값 시간을 넉넉한 상한(기대치 약 40배)으로 cargo test 에서 단언 (`ci-perf-gate`)

- 분류: `measurement`
- 병목: `algorithmic-complexity`, `correctness-risk`, `measurement-error`
- 사용 저장소: 14개

다른 이름: A10G 고정 기준값과 비교하는 예제별 성능·품질 게이트 + 커밋별 추세 피드 / AWS GPU 러너에서 PR마다 ASV asv compare, 솔버 반복 횟수 평균·최대도 지표 / GPU/CPU PID 이력 대비 120~130 % 경고·200 % 실패 / ODE·앙상블 종단 풀이 벤치 SUITE 를 PR 워크플로에서 / PR 마다 AirspeedVelocity 로 벤치 비교 결과를 요약 / PR 마다 base/head 두 커밋 벤치마크 비교 댓글 / PR 에 benchmark 라벨이 붙으면 AirspeedVelocity 로 그룹별 벤치 비교 / PR마다 AirspeedVelocity로 벤치 비교 요약 / check — 활성 이식본을 재빌드·재생 후 앱 벤치, 원본 변경·재생 실패·출력 불일치·A/A 밴드와 --max-slowdown 둘 다 넘는 회귀면 실패(재생 실패 이식은 자동 비활성) / gate-settings.json 의 함수별 max_times_original·max_ms 예산을 같은 이식 버전의 마지막 bench 결과로 gate 에서 검사 / pytest-benchmark 기준선 비교(평균 125% 초과면 실패) + memray 피크 메모리 + 스케일링 지수 + import 모듈 수를 Bencher 로 추적 / regbench 는 품질 지표만 실패시키고(±0.5 %) 시간·반복 수는 기준선 대비 표시. push 전 preflight 게이트 / 고정 장비 야간 실행 + 회귀 감지 + 이슈 자동 생성 / 핫패스 함수 중앙값 시간을 넉넉한 상한(기대치 약 40배)으로 cargo test 에서 단언

## 사례

### [CNCKitchen/smartInfillGenerator](../../analyses/CNCKitchen__smartInfillGenerator.md)

- 근거: [crates/filasim-core/src/bin/regbench.rs · 모듈 문서 (QUALITY Q 는 --check 에서 실패, INFO I 는 보고만)](https://github.com/CNCKitchen/smartInfillGenerator/blob/32e368c853caebdc530e6e50fc63ed5afdca7778/crates/filasim-core/src/bin/regbench.rs), [crates/filasim-core/tests/regbench-baseline.tsv · 기준선](https://github.com/CNCKitchen/smartInfillGenerator/blob/32e368c853caebdc530e6e50fc63ed5afdca7778/crates/filasim-core/tests/regbench-baseline.tsv), [scripts/preflight.mjs · pre-push gate](https://github.com/CNCKitchen/smartInfillGenerator/blob/32e368c853caebdc530e6e50fc63ed5afdca7778/scripts/preflight.mjs)
- 학습에 쓰는 법: 속도 리팩터링은 품질이 유지되는지를 게이트로 강제하고, 속도 변화는 보고만 한다.
- 함정: 시간은 실패 조건에서 뺐다. 기계 잡음·스레드 수 차이 때문

### [EL4CTEO/fast-anything](../../analyses/EL4CTEO__fast-anything.md)

- 근거: [src/check.rs · performance / evaluate](https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/check.rs)
- 학습에 쓰는 법: CI 에서 최적화된 학습 스텝이 정확도·처리량 둘 다 유지되는지 매 커밋 확인한다
- 함정: 노이즈 안이거나 출력이 가변이면 inconclusive 로 성공 종료
- 함정: --runs 최소 3

### [JuliaControl/ModelPredictiveControl.jl](../../analyses/JuliaControl__ModelPredictiveControl.jl.md)

- 근거: [.github/workflows/benchmark.yml · MilesCranmer/AirspeedVelocity.jl@action-v1](https://github.com/JuliaControl/ModelPredictiveControl.jl/blob/6542fb7638d9ff793c30af873b38ed64c6716592/.github/workflows/benchmark.yml), [benchmark/benchmarks.jl · SUITE](https://github.com/JuliaControl/ModelPredictiveControl.jl/blob/6542fb7638d9ff793c30af873b38ed64c6716592/benchmark/benchmarks.jl)
- 학습에 쓰는 법: 학습 코드 PR 마다 시뮬 스텝·추정기·제어기 그룹별 BenchmarkTools 결과를 기준 브랜치와 비교한다.
- 함정: ubuntu-latest 공용 러너라 잡음이 큼 - 회귀 차단이 아니라 PR 코멘트 비교

### [SciML/DifferentialEquations.jl](../../analyses/SciML__DifferentialEquations.jl.md)

- 근거: [benchmark/benchmarks.jl · SUITE](https://github.com/SciML/DifferentialEquations.jl/blob/315408726434ae798ed778f76f15b143adccbda5/benchmark/benchmarks.jl), [.github/workflows/benchmark.yml · benchmark](https://github.com/SciML/DifferentialEquations.jl/blob/315408726434ae798ed778f76f15b143adccbda5/.github/workflows/benchmark.yml)
- 학습에 쓰는 법: 단일 궤적과 앙상블(배치) 경로를 따로 벤치해 배치 오버헤드를 분리한다.

```
eprob = EnsembleProblem(ode_prob; prob_func)
SUITE["ensemble"]["serial_100"] = @benchmarkable solve($eprob, Tsit5(), EnsembleSerial(); trajectories = 100)
```

### [SciML/FiniteVolumeMethod.jl](../../analyses/SciML__FiniteVolumeMethod.jl.md)

- 근거: [.github/workflows/benchmark.yml · MilesCranmer/AirspeedVelocity.jl@action-v1](https://github.com/SciML/FiniteVolumeMethod.jl/blob/c763fd3f7d1ada547265ed1484e128c2537cd6de/.github/workflows/benchmark.yml), [benchmark/benchmarks.jl · SUITE](https://github.com/SciML/FiniteVolumeMethod.jl/blob/c763fd3f7d1ada547265ed1484e128c2537cd6de/benchmark/benchmarks.jl)
- 학습에 쓰는 법: 학습 스텝 벤치 묶음(SUITE)을 PR 마다 기준 브랜치와 비교해 회귀를 보이게 한다.
- 함정: ubuntu-latest 공유 러너 — 잡음 큼, 차단이 아니라 요약 보고(추정)

### [SciML/ModelingToolkit.jl](../../analyses/SciML__ModelingToolkit.jl.md)

- 근거: [.github/workflows/benchmark.yml · Benchmark this PR (BASE_SHA/HEAD_SHA checkout)](https://github.com/SciML/ModelingToolkit.jl/blob/a874c9604e6d7a5feb800c4f8a262ea8686bcff3/.github/workflows/benchmark.yml), [benchmark/benchmarks.jl · SUITE[mtkcompile / ODEProblem / init / sparse_analytical_jacobian]](https://github.com/SciML/ModelingToolkit.jl/blob/a874c9604e6d7a5feb800c4f8a262ea8686bcff3/benchmark/benchmarks.jl)
- 학습에 쓰는 법: 시뮬·학습 코드의 모델 빌드 시간과 RHS/야코비안 호출 시간을 따로 벤치 스위트로 만들어 PR 회귀를 잡는다.
- 함정: 첫 호출(mtkcompile(model), init(prob))을 벤치 전에 한 번 실행해 컴파일 시간을 빼고 잰다

```
SUITE["mtkcompile"] = @benchmarkable mtkcompile($model)
sparse_analytical_jacobian["f_iip"] = @benchmarkable $(prob.f.jac.f_iip)($out, ...)
```

### [SciML/OrdinaryDiffEq.jl](../../analyses/SciML__OrdinaryDiffEq.jl.md)

- 근거: [.github/workflows/benchmark.yml · AirspeedVelocity.jl action](https://github.com/SciML/OrdinaryDiffEq.jl/blob/fff26e8ae9f8e659f7bd40fe3898d585eac84afb/.github/workflows/benchmark.yml), [benchmark/benchmarks.jl · SUITE](https://github.com/SciML/OrdinaryDiffEq.jl/blob/fff26e8ae9f8e659f7bd40fe3898d585eac84afb/benchmark/benchmarks.jl)
- 학습에 쓰는 법: 시뮬·학습 스텝 벤치 묶음을 PR마다 기준 커밋과 비교
- 함정: ubuntu-latest 공용 러너라 잡음이 큼(고정 HW 아님)

### [breuerpeter/nexus](../../analyses/breuerpeter__nexus.md)

- 근거: [docs/reference/benchmarking.md · ## The regression gates](https://github.com/breuerpeter/nexus/blob/69cfbf86b6f87bffa21ecb9f3b1a4f5ace5a091e/docs/reference/benchmarking.md), [scripts/ci/examples_baselines.json · min_frac/max_frac](https://github.com/breuerpeter/nexus/blob/69cfbf86b6f87bffa21ecb9f3b1a4f5ace5a091e/scripts/ci/examples_baselines.json)
- 학습에 쓰는 법: 환경 steady 처리량과 학습 품질 지표를 같은 게이트에 넣어 속도 최적화가 결과를 바꾸지 않게 지킨다
- 함정: 기준값은 의도적 --update-baselines 실행으로만 갱신

### [erkamyaman/rust-anything](../../analyses/erkamyaman__rust-anything.md)

- 근거: [src/gate_settings.rs · budgets_check / evaluate_budgets](https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/gate_settings.rs)
- 학습에 쓰는 법: 학습 스텝 처리량(SPS) 하한을 예산으로 두고 회귀 시 통과 불가로 만든다
- 함정: gate 는 bench 를 직접 돌리지 않음 — bench 후 gate
- 함정: 예산 상향은 사용자만

### [newton-physics/newton](../../analyses/newton-physics__newton.md)

- 근거: [asv/benchmarks/simulation/bench_mujoco.py · bench_mujoco](https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/asv/benchmarks/simulation/bench_mujoco.py)
- 학습에 쓰는 법: 성능 회귀를 PR 단계에서 차단

### [pybamm-team/PyBaMM](../../analyses/pybamm-team__PyBaMM.md)

- 근거: [packages/pybamm/tests/benchmarks/README.md · --benchmark-compare-fail=mean:125% / scaling-exponent / peak-memory](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm/tests/benchmarks/README.md), [.github/workflows/benchmarks_pr.yml · Benchmarks (PR) - 경로 필터 후 Docker 이미지에서 실행](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/.github/workflows/benchmarks_pr.yml)
- 학습에 쓰는 법: 학습 스텝 시간·메모리·크기 대비 증가 지수를 PR 마다 기준선과 비교
- 함정: 피크 메모리는 앞 벤치의 캐시가 수 % 흔들어서 새 인터프리터에서 그 벤치만 실행

```
nox -s benchmark-time -- --benchmark-compare=baseline --benchmark-compare-fail=mean:125%
- scaling-exponent — p in time ~ size**p for each record_scaling series.
```

### [pytorch/benchmark](../../analyses/pytorch__benchmark.md)

- 근거: [regression_detector.py · 회귀 감지 진입점](https://github.com/pytorch/benchmark/blob/1b11265ba1eda66ac90330649a48c569693eee07/regression_detector.py)
- 학습에 쓰는 법: 학습 처리량 회귀를 CI에서 차단

### [trixi-framework/Trixi.jl](../../analyses/trixi-framework__Trixi.jl.md)

- 근거: [.github/hpc-benchmark.yml · alert_threshold 120% / fail_threshold 200%](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/.github/hpc-benchmark.yml), [.github/workflows/benchmark.yml · run_benchmarks.jl (PkgBenchmark judge vs main)](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/.github/workflows/benchmark.yml)
- 학습에 쓰는 법: 학습 처리량 회귀를 고정 장비 이력과 비교해 PR 단계에서 차단
- 함정: 클라우드 VM 결과는 흔들림 — 큰 차이와 할당량 차이만 믿을 것(문서)

### [viccuad/avian_fdm](../../analyses/viccuad__avian_fdm.md)

- 근거: [tests/perf_limits.rs · median_ns / check / scalar_lookup_under_100ns](https://github.com/viccuad/avian_fdm/blob/be5cd30eacc7de1976fc33e9c679df259b845c45/tests/perf_limits.rs)
- 학습에 쓰는 법: 환경 스텝 핫패스에 넉넉한 시간 상한 테스트를 둬 알고리즘 복잡도 회귀를 일반 테스트에서 차단한다.
- 함정: 커버리지 계측 빌드에서는 제외(#![cfg(not(coverage))])
- 함정: 미세 회귀는 못 잡고 O(n^2) 같은 파국적 회귀만 잡는 용도

```
/// Limits are ~40x the expected times on an AMD Ryzen 9 7950X so that slow CI runners pass without false positives.
fn median_ns<F: Fn()>(n: usize, f: F) -> u64 {
...
black_box(coeff.evaluate(black_box(0.087), black_box(2_000_000.0)));
```

