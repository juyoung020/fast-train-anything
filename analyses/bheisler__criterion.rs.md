# bheisler/criterion.rs

## 개요
Rust 통계 마이크로벤치. 선형 샘플링+부트스트랩 회귀, 투키 이상치, 기준 대비 변화 판정.

## 기법
- `linear-sampling-slope-estimate`: 샘플 i는 i·d회 반복, Σ = n(n+1)/2·d·met = 목표 시간. 기울기 = 1회 비용, 절편 = 고정 오버헤드.
- `bootstrap-change-detection`: 혼합 부트스트랩 t-검정(p<0.05) + 상대 변화 95% CI가 ±1% 밖이면 개선/회귀.
- `tukey-outlier-classification`: 1.5/3 IQR 울타리로 분류만, 버리지 않음.
- `setup-excluded-batched-iteration`: `iter_batched(setup, routine, BatchSize)`.
- `optimization-barrier-asm`: `std::hint::black_box`.

## 출처
- https://github.com/bheisler/criterion.rs/blob/3dbc6c618acb48885066422d81d50729aa17b2b7/src/lib.rs
- https://github.com/bheisler/criterion.rs/blob/3dbc6c618acb48885066422d81d50729aa17b2b7/src/analysis/mod.rs
- https://github.com/bheisler/criterion.rs/blob/3dbc6c618acb48885066422d81d50729aa17b2b7/src/analysis/compare.rs
- https://github.com/bheisler/criterion.rs/blob/3dbc6c618acb48885066422d81d50729aa17b2b7/src/bencher.rs
