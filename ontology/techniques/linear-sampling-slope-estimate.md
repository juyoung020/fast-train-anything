# 샘플마다 반복 수를 d,2d,..,nd로 늘려 시간-반복수 직선 기울기로 1회 비용 추정(상수 오버헤드 제거) (`linear-sampling-slope-estimate`)

- 분류: `measurement`
- 병목: `measurement-error`
- 사용 저장소: 1개

## 사례

### [bheisler/criterion.rs](../../analyses/bheisler__criterion.rs.md)

- 근거: [src/lib.rs · ActualSamplingMode::iteration_counts](https://github.com/bheisler/criterion.rs/blob/3dbc6c618acb48885066422d81d50729aa17b2b7/src/lib.rs), [src/analysis/mod.rs · regression (Slope::fit bootstrap)](https://github.com/bheisler/criterion.rs/blob/3dbc6c618acb48885066422d81d50729aa17b2b7/src/analysis/mod.rs)
- 학습에 쓰는 법: 학습 스텝 벤치를 반복 수 여러 개로 재서 기울기=스텝당 비용, 절편=고정 비용(동기화·런치)으로 분리
- 함정: 1회가 너무 길어 d=1이 되면 목표 시간 초과 경고 → Flat 샘플링 권장
- 함정: 워밍업 평균(met)으로 반복 수를 정하므로 워밍업이 짧으면 계획이 틀림

```
// Solve: [d + 2*d + 3*d + ... + n*d] * met = m_ns
let total_runs = n * (n + 1) / 2;
let d = ((m_ns as f64 / met / total_runs as f64).ceil() as u64).max(1);
data.bootstrap(config.nresamples, |d| (Slope::fit(&d).0,))
```

