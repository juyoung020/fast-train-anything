# 호장법의 두 우변을 한 번의 백슬래시로 같이 풀기 (`multi-rhs-single-factorization`)

- 분류: `linear-algebra`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [ONSAS/ONSAS](../../analyses/ONSAS__ONSAS.md)

- 근거: [src/core/computeDeltaU.m · computeDeltaU](https://github.com/ONSAS/ONSAS/blob/20ff7941dba283810d8b9dd035e18c07a2a81d23/src/core/computeDeltaU.m)
- 학습에 쓰는 법: 같은 접선행렬로 여러 우변(잔차·하중 방향·감도)을 풀 때 분해를 공유한다.

```
aux = systemDeltauMatrix \ systemDeltauRHS;
deltauast = aux(:, 1);
deltaubar = aux(:, 2);
```

