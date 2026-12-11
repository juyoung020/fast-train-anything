# 이전 기준과의 차이를 부트스트랩 t-검정(p<0.05)과 상대 변화 신뢰구간이 잡음 문턱(±1%) 밖인지로 판정 (`bootstrap-change-detection`)

- 분류: `measurement`
- 병목: `measurement-error`
- 사용 저장소: 1개

## 사례

### [bheisler/criterion.rs](../../analyses/bheisler__criterion.rs.md)

- 근거: [src/analysis/compare.rs · t_test, estimates (relative distributions)](https://github.com/bheisler/criterion.rs/blob/3dbc6c618acb48885066422d81d50729aa17b2b7/src/analysis/compare.rs), [src/lib.rs · Config 기본값 noise_threshold 0.01, significance_level 0.05, nresamples 100_000](https://github.com/bheisler/criterion.rs/blob/3dbc6c618acb48885066422d81d50729aa17b2b7/src/lib.rs)
- 학습에 쓰는 법: 최적화 PR마다 기준 대비 '유의+문턱 초과'일 때만 개선/회귀로 판정
- 함정: 통계적으로 유의해도 변화가 1% 안이면 '잡음 내 변화'로 보고

```
confidence_level: 0.95, measurement_time: Duration::from_secs(5),
noise_threshold: 0.01, nresamples: 100_000, sample_size: 100,
significance_level: 0.05, warm_up_time: Duration::from_secs(3),
```

