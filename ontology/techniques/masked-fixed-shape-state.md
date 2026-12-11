# 가변 개수 객체·도로점을 최대 크기 배열 + valid 마스크로 표현(MaskedArray), 연산은 where 로 (`masked-fixed-shape-state`)

- 분류: `memory-layout`
- 병목: `branch-divergence`, `recompilation`
- 사용 저장소: 1개

## 사례

### [waymo-research/waymax](../../analyses/waymo-research__waymax.md)

- 근거: [waymax/datatypes/array.py · MaskedArray](https://github.com/waymo-research/waymax/blob/a64dfec9be8576b60d9cecc94f406d9812d4a7d0/waymax/datatypes/array.py)
- 학습에 쓰는 법: 시나리오마다 개체 수가 달라도 shape 고정 → 재컴파일 없음, vmap 가능
- 함정: 패딩 비율이 크면 계산 낭비(최대 객체 수 기준)

```
class MaskedArray:  value: jax.Array; valid: jax.Array
def masked_value(self, fill_value=0.0): ...
```

