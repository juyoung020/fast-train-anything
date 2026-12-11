# 프로파일로 모델 선택이 87% 임을 찾고 단계별 비용 모델 문서화 (`amdahl-split-timing`)

- 분류: `diagnose`
- 병목: `developer-time`, `measurement-error`
- 사용 저장소: 10개

다른 이름: 내부 솔버 시간과 전체 시간을 분리 집계 / 단계별 chrono 타이머 출력 / 단계별 내장 프로파일 타이머 / 단계별 타이머(profile_phases) / 롤아웃·정책 갱신·잡음 생성 시간을 단계별로 측정(rollouts_compute_time 등) / 목적함수 시간과 반복당 전체 시간을 비교해 병목 위치 판정 / 물리 비용과 나머지를 분리해 end-to-end 상한을 Amdahl 식으로 계산 / 자체 시간(+이식이 덮을 헬퍼)이 실행의 2% 미만이면 'time is in callees/I/O' 로 표시해 이식 후보에서 제외 / 잔차·야코비안·솔버 오버헤드 시간 분리 / 프로파일로 모델 선택이 87% 임을 찾고 단계별 비용 모델 문서화

## 사례

### [DLR-AMR/t8code](../../analyses/DLR-AMR__t8code.md)

- 근거: [src/t8_forest/t8_forest_partition.cxx · forest->profile->forest_offsets_runtime = -sc_MPI_Wtime ()](https://github.com/DLR-AMR/t8code/blob/4d2175a38868a7a75c6ec83460230e615d0ba47a/src/t8_forest/t8_forest_partition.cxx), [benchmarks/t8_time_fractal.cxx · sc_stats_accumulate / sc_stats_compute](https://github.com/DLR-AMR/t8code/blob/4d2175a38868a7a75c6ec83460230e615d0ba47a/benchmarks/t8_time_fractal.cxx)
- 학습에 쓰는 법: 적응·분할·고스트 단계별 시간을 따로 누적하고 rank 간 min/max/평균 통계로 출력

### [EL4CTEO/fast-anything](../../analyses/EL4CTEO__fast-anything.md)

- 근거: [src/hotspot.rs · WORTH_IT / Hotspot::worth_it](https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/hotspot.rs)
- 학습에 쓰는 법: 학습 스텝 시간 중 자체 계산 비중이 작은 함수(데이터 대기·통신)는 커널화 대상에서 뺀다
- 함정: 총 시간이 커도 DB·네트워크·라이브러리 대기는 이식으로 못 줄임
- 함정: --calibrate 로 프로파일러 오버헤드 측정

```
pub const WORTH_IT: f64 = 0.02;
```

### [LuoXueling/MechFoundry](../../analyses/LuoXueling__MechFoundry.md)

- 근거: [src/warp_wrapper/core/diagnostics.py · 추정: profile_phases](https://github.com/LuoXueling/MechFoundry/blob/5eced5ab9c72b147e44f35c471da7c54415e564e/src/warp_wrapper/core/diagnostics.py)
- 학습에 쓰는 법: 준비·조립·풀이 단계 시간을 분리해 다음 최적화 대상을 고른다.

### [MmgTools/mmg](../../analyses/MmgTools__mmg.md)

- 근거: [src/mmg3d/libmmg3d.c · chrono(ON,&(ctim[3])) ... PHASE 2 COMPLETED](https://github.com/MmgTools/mmg/blob/8ed2259164fa4c90be6301d247ecb1db7bd61228/src/mmg3d/libmmg3d.c)
- 학습에 쓰는 법: 분석·적응·마무리 단계 시간을 따로 출력

### [gfo-project/Gradient-Free-Optimizers](../../analyses/gfo-project__Gradient-Free-Optimizers.md)

- 근거: [docs/source/troubleshooting/performance.rst · Profile the Objective Function](https://github.com/gfo-project/Gradient-Free-Optimizers/blob/a34e2f106f1a1709652951c9b3a55af3d7b880cc/docs/source/troubleshooting/performance.rst), [src/gradient_free_optimizers/_times_tracker.py · (평가/반복 시간 추적)](https://github.com/gfo-project/Gradient-Free-Optimizers/blob/a34e2f106f1a1709652951c9b3a55af3d7b880cc/src/gradient_free_optimizers/_times_tracker.py)
- 학습에 쓰는 법: HPO 오버헤드(제안 계산)와 평가(학습) 시간을 따로 기록한다.

### [google-deepmind/mujoco_mpc](../../analyses/google-deepmind__mujoco_mpc.md)

- 근거: [mjpc/planners/sampling/planner.cc · rollouts_compute_time / noise_compute_time](https://github.com/google-deepmind/mujoco_mpc/blob/ff572a21e7c2bf9fda62e1862a758da7e9a8719b/mjpc/planners/sampling/planner.cc)
- 학습에 쓰는 법: 플래너 루프 단계별 시간을 기록해 GUI/로그에 표시.

### [jump-dev/MultiObjectiveAlgorithms.jl](../../analyses/jump-dev__MultiObjectiveAlgorithms.jl.md)

- 근거: [src/MultiObjectiveAlgorithms.jl · optimize_inner!](https://github.com/jump-dev/MultiObjectiveAlgorithms.jl/blob/5a03dbf8605614efca19a9cd63b02132b06523d1/src/MultiObjectiveAlgorithms.jl), [papers/Dowson_et_al_2026/main.jl · percent_time](https://github.com/jump-dev/MultiObjectiveAlgorithms.jl/blob/5a03dbf8605614efca19a9cd63b02132b06523d1/papers/Dowson_et_al_2026/main.jl)
- 효과: claim: 2목적은 내부 99%, 4목적은 68%; source: papers/Dowson_et_al_2026/final_results.out; conditions: Gurobi, MOKP
- 학습에 쓰는 법: 학습 루프도 물리/추론/업데이트 시간을 래퍼에서 누적해 어디를 줄일지 먼저 정한다.

```
function optimize_inner!(model::Optimizer)
    start_time = time()
    ...
    model.solve_time_inner += time() - start_time
    model.subproblem_count += 1
```

### [juyoung020/jsbsim-f16-cuda](../../analyses/juyoung020__jsbsim-f16-cuda.md)

- 근거: [docs/benchmarks.md · Simulator vs. end-to-end training](https://github.com/juyoung020/jsbsim-f16-cuda/blob/1462017f6a5c724f9780c5d65b0c9552538ef426/docs/benchmarks.md)
- 효과: claim: 물리 18 % → 커널화로 이터 19.0 s → 15.6 s(1/(1−0.18)≈1.22 와 일치), 커널 후 물리 비중 약 0.2 %; source: docs/benchmarks.md; conditions: PPO 1024×2, 65,500 env, 96 결정 스텝×6 프레임
- 학습에 쓰는 법: 시뮬 최적화에 들어가기 전 이터당 시뮬 비중 p 를 재 1/(1−p) 상한을 먼저 계산한다.
- 함정: 시뮬이 수만 배 빨라져도 학습 전체는 시뮬이 차지하던 비중만큼만 빨라진다 — 병목은 학습 쪽으로 이동

```
speedup = (T_sim_old + T_rest) / (T_sim_new + T_rest)
```

### [the-dual-space/pysamoo](../../analyses/the-dual-space__pysamoo.md)

- 근거: [docs/PERFORMANCE.md · 1. Where the time goes](https://github.com/the-dual-space/pysamoo/blob/d7c839bcb592371398cf72693d09e2584099dda7/docs/PERFORMANCE.md)
- 학습에 쓰는 법: 최적화 전에 적합/획득/평가 세 단계 비중을 재고 가장 큰 곳부터 줄인다.

### [turbo-sim/pysolver_view](../../analyses/turbo-sim__pysolver_view.md)

- 근거: [docs/development/timing.md · Solver overhead = Instrumented total - residual - Jacobian](https://github.com/turbo-sim/pysolver_view/blob/6826078ae0901e24782a804d05c90a993bec476c/docs/development/timing.md)
- 학습에 쓰는 법: 모델 평가 비용과 알고리즘 오버헤드 중 어디를 줄여야 하는지 먼저 가른다.
- 함정: 솔버 오버헤드에는 선형대수 외 파이썬 관리·이력 저장이 섞임. 이력 전체/요약 비교 실험을 따로 둔다

