# 메인 머지마다 짧은 비동기 벤치 실행·커밋 링크 추세 대시보드, 구성 고정 시리즈 분리 (`ci-perf-gate`)

- 분류: `measurement`
- 병목: `correctness-risk`, `measurement-error`
- 사용 저장소: 11개

다른 이름: A10G 고정 기준값과 비교하는 예제별 성능·품질 게이트 + 커밋별 추세 피드 / AWS GPU 러너에서 PR 마다 ASV 비교, 솔버 반복 평균·최대, p95 스텝 시간·CV%·실시간 배율 추적 / GPU/CPU PID 이력 대비 120~130 % 경고·200 % 실패 / ODE·앙상블 종단 풀이 벤치 SUITE 를 PR 워크플로에서 / PR 마다 AirspeedVelocity 로 벤치 비교 결과를 요약 / PR 마다 base/head 두 커밋 벤치마크 비교 댓글 / PR 에 benchmark 라벨이 붙으면 AirspeedVelocity 로 그룹별 벤치 비교 / PR마다 AirspeedVelocity로 벤치 비교 요약 / check — 활성 이식본을 재빌드·재생 후 앱 벤치, 원본 변경·재생 실패·출력 불일치·A/A 밴드와 --max-slowdown 둘 다 넘는 회귀면 실패(재생 실패 이식은 자동 비활성) / pytest-benchmark 기준선 비교(평균 125% 초과면 실패) + memray 피크 메모리 + 스케일링 지수 + import 모듈 수를 Bencher 로 추적 / 메인 머지마다 짧은 비동기 벤치 실행·커밋 링크 추세 대시보드, 구성 고정 시리즈 분리

## 사례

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

### [newton-physics/newton](../../analyses/newton-physics__newton.md)

- 근거: [.github/workflows/pr_target_aws_gpu_benchmarks.yml · (ASV PR 비교)](https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/.github/workflows/pr_target_aws_gpu_benchmarks.yml), [asv/benchmarks/simulation/bench_mujoco.py · track_solver_niter_mean / track_p95_step_ms / track_step_time_cv_pct / track_real_time_factor](https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/asv/benchmarks/simulation/bench_mujoco.py)
- 학습에 쓰는 법: 속도 지표와 함께 솔버 반복 수(작업량)·꼬리 지연(p95)·변동계수를 회귀 추적.
- 함정: 실시간 벤치는 접촉 수가 0 < n <= naconmax 인지 확인 후 결과 채택

```
def track_step_time_cv_pct(self, durations) -> float:
    ...
    return 100.0 * math.sqrt(variance) / mean
```

### [pybamm-team/PyBaMM](../../analyses/pybamm-team__PyBaMM.md)

- 근거: [packages/pybamm/tests/benchmarks/README.md · --benchmark-compare-fail=mean:125% / scaling-exponent / peak-memory](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm/tests/benchmarks/README.md), [.github/workflows/benchmarks_pr.yml · Benchmarks (PR) - 경로 필터 후 Docker 이미지에서 실행](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/.github/workflows/benchmarks_pr.yml)
- 학습에 쓰는 법: 학습 스텝 시간·메모리·크기 대비 증가 지수를 PR 마다 기준선과 비교
- 함정: 피크 메모리는 앞 벤치의 캐시가 수 % 흔들어서 새 인터프리터에서 그 벤치만 실행

```
nox -s benchmark-time -- --benchmark-compare=baseline --benchmark-compare-fail=mean:125%
- scaling-exponent — p in time ~ size**p for each record_scaling series.
```

### [pytorch/rl](../../analyses/pytorch__rl.md)

- 근거: [benchmarks/ASYNC_BENCHMARKS.md · Continuous async environment benchmarks](https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/benchmarks/ASYNC_BENCHMARKS.md)
- 학습에 쓰는 법: 수집 처리량을 커밋마다 같은 작업부하로 측정해 회귀를 추적한다.
- 함정: 통합 곡선(integrated)과 기능별 고정 시리즈를 분리해 어떤 옵션이 변화를 만들었는지 귀속
- 함정: 마지막 수집 배치가 예산을 넘으면 잘라서 처리량 계산(과대 계상 방지)
- 함정: 새 프로세스 3회 반복, torch 스레드 1, 시드 고정

```
Setup, process startup, graph capture and warm-up are excluded from measurements.
Each round checks its exact emitted transition budget.
absence is never reported as zero time or as a speedup.
```

### [trixi-framework/Trixi.jl](../../analyses/trixi-framework__Trixi.jl.md)

- 근거: [.github/hpc-benchmark.yml · alert_threshold 120% / fail_threshold 200%](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/.github/hpc-benchmark.yml), [.github/workflows/benchmark.yml · run_benchmarks.jl (PkgBenchmark judge vs main)](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/.github/workflows/benchmark.yml)
- 학습에 쓰는 법: 학습 처리량 회귀를 고정 장비 이력과 비교해 PR 단계에서 차단
- 함정: 클라우드 VM 결과는 흔들림 — 큰 차이와 할당량 차이만 믿을 것(문서)

