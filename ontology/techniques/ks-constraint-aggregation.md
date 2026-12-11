# 다수 제약을 오버플로 안전 Kreisselmeier-Steinhauser 매끄러운 최대로 집계 (`ks-constraint-aggregation`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`, `ill-conditioning`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [UIUC-ESDL/SPI2py](../../analyses/UIUC-ESDL__SPI2py.md)

- 근거: [src/SPI2py/models/utilities/aggregation.py · kreisselmeier_steinhauser_max](https://github.com/UIUC-ESDL/SPI2py/blob/f0cf58413cee49140ca71bf166cdba02e1a57f4e/src/SPI2py/models/utilities/aggregation.py)
- 학습에 쓰는 법: 충돌·거리 제약 수천 개를 하나의 미분 가능한 스칼라로 묶어 adjoint 비용을 제약 수와 무관하게
- 함정: rho(기본 100)가 크면 날카롭지만 조건수 악화, 작으면 보수적 과대평가

```
max_constraint = jnp.max(constraints, axis=axis, keepdims=True)
shifted_constraints = constraints - max_constraint
ks = max_constraint + jnp.log(jnp.sum(jnp.exp(rho * shifted_constraints), ...)) / rho
```

