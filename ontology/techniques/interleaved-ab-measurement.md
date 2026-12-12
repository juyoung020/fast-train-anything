# 기준선 저장 없이 두 git ref 를 같은 기계에서 교대 실행(새 인터프리터 (`interleaved-ab-measurement`)

- 분류: `measurement`
- 병목: `measurement-error`, `thread-oversubscription`
- 사용 저장소: 11개

다른 이름: CPU 스레드 1개 고정, 워밍업 1회 후 새 프로세스로 7회 반복한 중앙값 측정. 원본과 최종판을 같은 하네스로 비교하고 동시 실행 프로세스를 금지 / 같은 프로세스 ABBA 교차 측정 / 기준(cuBLASLt)과 번갈아 짝지어 재고, 입력 회전·클럭 고정·L2 비우기·쿨다운으로 잡음 통제 / 기준(eager)과 후보(compiled)를 반복마다 번갈아 실행해 주파수·부하 변화를 상쇄, 중앙값 속도비 / 기준선 저장 없이 두 git ref 를 같은 기계에서 교대 실행(새 인터프리터, 워밍업, gc.collect+gc.freeze, 최소값 통계), 비율+최소 차 두 조건과 재확인 실행, A/A 로 잡음 바닥 보정 / 두 구현을 번갈아 앞뒤로 붙여 재고, 쌍별 비율의 중앙값·범위로 보고 / 두 리비전 바이너리를 교대 순서로 쌍 실행, 워밍업 1회 버리고 중앙값·범위·부하 기록 / 두 트리를 새로 export 해 같은 GPU에서 번갈아 측정 / 라운드마다 원본·원본(A/A 대조)·Rust 3면을 왼쪽 회전 순서로 실행, A/A 변화의 사분위 범위를 노이즈 밴드로 삼아 Rust 변화 사분위가 밴드 밖일 때만 faster/slower / 무작위·교차 라운드, BLAS 1스레드, 깨끗한/계측 실행 분리 타이밍 / 변형을 별도 프로세스로 교대 실행해 중앙값 비교

## 사례

### [EL4CTEO/fast-anything](../../analyses/EL4CTEO__fast-anything.md)

- 근거: [src/bench.rs · order / verdict / Spread::band / quartiles](https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/bench.rs)
- 학습에 쓰는 법: 학습 처리량 비교 때 같은 설정을 두 번 돌려 노이즈 밴드를 먼저 재고 그 밖일 때만 개선으로 인정한다
- 함정: 기본 5라운드 = 원본 11회·Rust 6회(사이드별 워밍업 1)
- 함정: 벽시계로 판정, CPU 시간(자식 프로세스 합, Windows Job Object)은 코어 비용 참고용
- 함정: 원본 출력이 실행마다 다르면 inconclusive

```
fn verdict(aa: &Spread, change: &Spread) -> Verdict {
    let band = aa.band();
    if change.q3 < -band { Verdict::Faster }
    else if change.q1 > band { Verdict::Slower }
    else { Verdict::Noise }
}
```

### [JustVugg/colibri](../../analyses/JustVugg__colibri.md)

- 근거: [docs/benchmarking.md · Change one variable at a time ... interleave baseline and candidate](https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/docs/benchmarking.md), [docs/experiments/glm52-decode-failure-ledger-2026-07-31.md · Do not compare separate processes without an interleaved ABBA control](https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/docs/experiments/glm52-decode-failure-ledger-2026-07-31.md)
- 효과: claim: 프로세스 간 +7.1% 로 보이던 융합 커널이 같은 프로세스 ABBA 에선 -18.8%; source: docs/experiments/glm52-decode-failure-ledger-2026-07-31.md; conditions: 같은 예측 출력
- 학습에 쓰는 법: 학습 속도 A/B 는 같은 세션에서 번갈아 재고 독립 대조 지표(CPU 대역폭 등)가 흔들리면 측정 중단.

### [LuoXueling/MechFoundry](../../analyses/LuoXueling__MechFoundry.md)

- 근거: [examples/benchmarks/overview_performance/run.py · benchmark script](https://github.com/LuoXueling/MechFoundry/blob/5eced5ab9c72b147e44f35c471da7c54415e564e/examples/benchmarks/overview_performance/run.py)
- 학습에 쓰는 법: 학습 속도 개선 전후 비교는 같은 장비에서 번갈아 돌려 온도·부하 드리프트를 상쇄한다.

### [PINNeAPPle-Labs/PINNeAPPle](../../analyses/PINNeAPPle-Labs__PINNeAPPle.md)

- 근거: [benchmarks/native_backend.py · _pairs](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/benchmarks/native_backend.py)
- 학습에 쓰는 법: 학습 속도 A/B를 공유 GPU/CPU에서 잴 때 블록 단위가 아니라 교차 쌍으로 재고 비율 중앙값 보고.
- 함정: 대체 경로를 네이티브인 척 재지 않도록 컴파일러 없으면 참조 시간만 기록

```
Timing the two backends in separate blocks was the first version, and on a machine that is
also running other work it produced speedups that disagreed with themselves by a factor of four
Interleaving them pairs every C measurement with an adjacent NumPy one
```

### [anomalyco/rune](../../analyses/anomalyco__rune.md)

- 근거: [scripts/bench-streaming-commit.py · module docstring "Alternate two perf-profile streaming_commit_bench binaries"](https://github.com/anomalyco/rune/blob/4262ca1a28ff4dc247810d8b9ba00a9789755459/scripts/bench-streaming-commit.py), [perf/streaming-commit.md · Paired measurements](https://github.com/anomalyco/rune/blob/4262ca1a28ff4dc247810d8b9ba00a9789755459/perf/streaming-commit.md)
- 학습에 쓰는 법: 학습 스텝 최적화 전후 비교를 같은 기계에서 교대 실행(ABAB…)으로 하고 os.getloadavg 를 같이 기록한다.
- 함정: 부하가 높은 배치는 타이밍 결론을 못 낸다. 버리지 말고 '잡음 실험'으로 남긴다.
- 함정: 중첩된 단계 시간(view, layout)을 commit 에 더하지 말 것.

```
The runner discards one warm-up per binary, alternates order in seven pairs,
records machine load and every result, and reports medians and ranges.
Time advances deterministically; the process does not sleep to pace frames.
```

### [dietmarwo/SQP-craft](../../analyses/dietmarwo__SQP-craft.md)

- 근거: [docs/performance-30/RESULTS.md · One pinned numerical thread, one warmup plus seven measured fresh-process repetitions](https://github.com/dietmarwo/SQP-craft/blob/912875425e277750b42ccba992d4561e8d4a0da2/docs/performance-30/RESULTS.md)
- 학습에 쓰는 법: 속도 개선 판정은 고정 스레드, 새 프로세스, 중앙값으로 하고, 잡음이 의심되면 반복 수를 늘려 다시 잰다.
- 함정: 12% 회귀처럼 보였던 측정을 9회 반복으로 재확인하니 1% 미만이었다. 느린 표본도 지우지 않고 남겼다

### [optiland/optiland](../../analyses/optiland__optiland.md)

- 근거: [benchmarks/perf_regression.py · 모듈 docstring (--fail-ratio, --min-delta, --confirm-repeats)](https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/benchmarks/perf_regression.py)
- 학습에 쓰는 법: 학습 스텝 최적화 판정을 저장된 절대 기준선 대신 같은 기계 A/B 교차 측정 + A/A 잡음 보정으로
- 함정: 최소값은 일부 호출에서만 생기는 비용을 못 봄(문서 명시)
- 함정: 공유 CI 러너 잡음이 커서 작은 회귀는 통과할 수 있음 — 조용한 로컬에서도 측정
- 함정: 의존성이 바뀌는 PR 은 사과와 오렌지 비교

```
# Each repeat runs each ref once, in a fresh interpreter. The order alternates between repeats
# The statistic is the minimum over all timed calls of all repeats.
# surfaces_trace_conic_oap gave ratios of 1.22 and 0.80 (same code, GitHub runners)
```

### [pranjalssh/fast.cu](../../analyses/pranjalssh__fast.cu.md)

- 근거: [gb300/nvfp4/README.md · Benchmark modes: current / clock-pinned / sustained / triton](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/README.md), [h100/matmul.cu · verify against cuBLAS (also serves as warmup), repeat_times](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul.cu)
- 학습에 쓰는 법: 학습 스텝 최적화 전후 비교를 같은 프로세스에서 번갈아 재고, 열·클럭 변동을 분리한다
- 함정: 매 실행마다 정확도·결정성 검사를 먼저 통과해야 시간 측정
- 함정: 짝 라운드 승수(paired rounds won)를 같이 보고

```
- `current`: rotating inputs, alternating ours/cuBLASLt order, five paired rounds.
- `clock-pinned`: the same protocol with the SM clock fixed at 1305 MHz.
- `sustained`: alternating 60-second blocks and post-warmup tail latency.
- `triton`: hot-loop timing with a 256 MiB L2 clear before each measured launch.
```

### [pytorch/benchmark](../../analyses/pytorch__benchmark.md)

- 근거: [userbenchmark/dynamo/dynamobench/common.py · speedup_experiment](https://github.com/pytorch/benchmark/blob/1b11265ba1eda66ac90330649a48c569693eee07/userbenchmark/dynamo/dynamobench/common.py)
- 학습에 쓰는 법: 최적화 전/후 학습 스텝을 같은 프로세스에서 번갈아 재서 비교
- 함정: 입력 무작위화(randomize_input) 시 결과 정확도도 함께 검사해야 함
- 함정: 프로파일러를 켠 채 잰 시간은 쓰지 않음

```
for rep in trange(args.repeat, desc="running benchmark"):
    # interleave the runs to handle frequency scaling and load changes
    with torch.compiler.set_stance("force_eager"):
        timings[rep, 0], expected_output = timed(model, model_iter_fn, inputs, ...)
    timings[rep, 1], actual_output = timed(model, frozen_model_iter_fn, inputs, ...)
# 프로파일러 트레이스는 별도 실행에서 — 벽시계 수치 오염 방지
```

### [tangency-labs/fieldcraft](../../analyses/tangency-labs__fieldcraft.md)

- 근거: [docs/manual/fluid/gpu.md · les_cost (variants run alternately as separate processes with FIELDCRAFT_LES_VARIANT)](https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/docs/manual/fluid/gpu.md)
- 학습에 쓰는 법: 커널 변형 비교 시 같은 프로세스 안 순차 실행 대신 교대 프로세스로 열·캐시 편향 제거.

### [turbo-sim/pysolver_view](../../analyses/turbo-sim__pysolver_view.md)

- 근거: [docs/development/timing.md · What each timing means / Fairness and interpretation](https://github.com/turbo-sim/pysolver_view/blob/6826078ae0901e24782a804d05c90a993bec476c/docs/development/timing.md), [development/root_step_control/run_timing_benchmark.py · main](https://github.com/turbo-sim/pysolver_view/blob/6826078ae0901e24782a804d05c90a993bec476c/development/root_step_control/run_timing_benchmark.py)
- 학습에 쓰는 법: 학습 스텝 최적화 전후 비교 때 무작위 교차 실행·워밍업 제외·계측/무계측 분리로 측정 오차를 없앤다.
- 함정: BLAS/OpenMP 스레드 수는 NumPy import 전에 정해야 해서 python -m 대신 파일 직접 실행
- 함정: 계측 타이머는 측정 대상 함수를 임시 교체하고 예외에서도 복구. 계측 실행 시간을 깨끗한 총시간으로 쓰지 않음
- 함정: 네이티브(MINPACK) 내부 커널 시간은 0 이 아니라 '없음'으로 보고

```
21 randomized/interleaved timing rounds, five solves per batch,
three warmup solves per problem/solver. Each configuration has both clean
total-time measurements and separate instrumented measurements.
```

