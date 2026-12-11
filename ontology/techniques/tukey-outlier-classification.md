# 사분위 울타리(1.5·3 IQR)로 이상치를 경미/심각으로 분류해 보고 (`tukey-outlier-classification`)

- 분류: `measurement`
- 병목: `measurement-error`, `tail-latency`
- 사용 저장소: 1개

## 사례

### [bheisler/criterion.rs](../../analyses/bheisler__criterion.rs.md)

- 근거: [src/analysis/mod.rs · tukey::classify](https://github.com/bheisler/criterion.rs/blob/3dbc6c618acb48885066422d81d50729aa17b2b7/src/analysis/mod.rs)
- 학습에 쓰는 법: 스텝 시간 분포의 꼬리(GC·체크포인트 저장)를 버리지 말고 따로 센다
- 함정: 이상치를 버리지 않고 보고만 함(꼬리 지연 정보 보존)

