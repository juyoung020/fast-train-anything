# 정확한 분석기와 빠른 근사 분석기 두 가지(크기에 따라 선택) (`fast-vs-complete-analyzer`)

- 분류: `algo-selection`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [jbussemaker/adsg-core](../../analyses/jbussemaker__adsg-core.md)

- 근거: [adsg_core/optimization/hierarchy/fast.py · FastHierarchyAnalyzer](https://github.com/jbussemaker/adsg-core/blob/c8e01c2782c7f5cba8c622432f56c6019bab7474/adsg_core/optimization/hierarchy/fast.py), [adsg_core/optimization/hierarchy/complete.py · SelChoiceEncHierarchyAnalyzer](https://github.com/jbussemaker/adsg-core/blob/c8e01c2782c7f5cba8c622432f56c6019bab7474/adsg_core/optimization/hierarchy/complete.py)
- 학습에 쓰는 법: 환경 분석(유효 행동 수 계산 등)도 작은 문제는 정확판, 큰 문제는 상한 근사판으로 나눈다.
- 함정: 빠른 판은 조합 수를 데카르트 곱 상한으로만 주고 일부 정보를 못 준다

```
Hierarchy analyzer that ignores most of the choice interactions and thereby
cannot provide some information, however should work quickly for any design space size.
# Cartesian product as upper bound
```

