# bheisler/criterion.rs

## Overview
A Rust statistical microbenchmark. Linear sampling + bootstrap regression, Tukey outliers, and change judgment against a baseline.

## Techniques
- `linear-sampling-slope-estimate`: sample i runs i·d iterations, Σ = n(n+1)/2·d·met = target time. Slope = cost of one iteration, intercept = fixed overhead.
- `bootstrap-change-detection`: mixed-bootstrap t-test (p<0.05) + improvement/regression if the relative-change 95% CI is outside ±1%.
- `tukey-outlier-classification`: classification only with 1.5/3 IQR fences; nothing is discarded.
- `setup-warmup-outside-timer`: `iter_batched(setup, routine, BatchSize)`.
- `optimization-barrier-asm`: `std::hint::black_box`.

## Sources
- https://github.com/bheisler/criterion.rs/blob/3dbc6c618acb48885066422d81d50729aa17b2b7/src/lib.rs
- https://github.com/bheisler/criterion.rs/blob/3dbc6c618acb48885066422d81d50729aa17b2b7/src/analysis/mod.rs
- https://github.com/bheisler/criterion.rs/blob/3dbc6c618acb48885066422d81d50729aa17b2b7/src/analysis/compare.rs
- https://github.com/bheisler/criterion.rs/blob/3dbc6c618acb48885066422d81d50729aa17b2b7/src/bencher.rs
