# 무작위·교차 라운드, BLAS 1스레드, 깨끗한/계측 실행 분리 타이밍 (`interleaved-ab-measurement`)

- 분류: `measurement`
- 병목: `measurement-error`
- 사용 저장소: 4개 · 씨앗 목록에 없는 새 기법

다른 이름: 같은 프로세스 ABBA 교차 측정 / 두 트리를 새로 export 해 같은 GPU에서 번갈아 측정 / 라운드마다 원본·원본(A/A 대조)·Rust 3면을 왼쪽 회전 순서로 실행, A/A 변화의 사분위 범위를 노이즈 밴드로 삼아 Rust 변화 사분위가 밴드 밖일 때만 faster/slower / 무작위·교차 라운드, BLAS 1스레드, 깨끗한/계측 실행 분리 타이밍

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

