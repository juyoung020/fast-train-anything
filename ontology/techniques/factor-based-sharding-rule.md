# 연산마다 차원을 공유 인자(factor, reshape 는 복합 인자)로 표현해 '같은 인자는 같은 축으로 분할' 규칙 하나로 모든 연산 전파 (`factor-based-sharding-rule`)

- 분류: `parallelism-model`
- 병목: `communication`, `developer-time`
- 사용 저장소: 1개

## 사례

### [openxla/shardy](../../analyses/openxla__shardy.md)

- 근거: [docs/propagation.md · Operation sharding rule / Compound factors](https://github.com/openxla/shardy/blob/0d92e32d7e3eb2101665383d2f8ece50e4107050/docs/propagation.md), [shardy/dialect/sdy/transforms/propagation/basic_factor_propagation.cc · BasicFactorPropagation](https://github.com/openxla/shardy/blob/0d92e32d7e3eb2101665383d2f8ece50e4107050/shardy/dialect/sdy/transforms/propagation/basic_factor_propagation.cc)
- 학습에 쓰는 법: 직접 분산 코드를 짤 때도 텐서 차원을 '공유 인자'로 적어 두면 어느 연산 뒤 통신이 필요한지 기계적으로 보인다
- 함정: reshape 에서 차원 하나가 여러 인자로 쪼개질 때 인자 크기를 저장해야 분할 가능 여부 판단

```
**Shardy propagates sharding axes along factors instead of dimensions**.
The dimension of size 8 here is essentially composed of the factors 2 and 4,
```

