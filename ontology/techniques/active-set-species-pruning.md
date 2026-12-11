# 몰분율이 임계(-log tolMoles) 아래인 미량종을 반복 중 계에서 제거해 행렬 축소 (`active-set-species-pruning`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`, `ill-conditioning`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [CombustionToolbox/combustion_toolbox](../../analyses/CombustionToolbox__combustion_toolbox.md)

- 근거: [+combustiontoolbox/+equilibrium/@EquilibriumSolver/equilibriumGibbs.m · obj.updateTemp, removeElements, filterSpeciesTemperatureRange](https://github.com/CombustionToolbox/combustion_toolbox/blob/fe1c1c68db50fbd5788c0d860366ce9357889685/+combustiontoolbox/+equilibrium/@EquilibriumSolver/equilibriumGibbs.m)
- 학습에 쓰는 법: 활성 접촉·제약만 남기는 활성 집합 방식으로 내부 풀이 크기 축소
- 함정: 제거된 종이 다시 필요해질 수 있어 응축상·이온 확인 단계 별도

```
SIZE = -log(obj.tolMoles);
[index, indexCondensed, indexGas, indexIons, NG, NS, N] = obj.updateTemp(N, index, ...);
```

