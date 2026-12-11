# 원통형/지라섹 호장 연속법 + 판별식 음수 시 호장 반감 (`arc-length-continuation`)

- 분류: `warm-start-continuation`
- 병목: `correctness-risk`, `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [ONSAS/ONSAS](../../analyses/ONSAS__ONSAS.md)

- 근거: [src/core/computeDeltaU.m · computeDeltaU](https://github.com/ONSAS/ONSAS/blob/20ff7941dba283810d8b9dd035e18c07a2a81d23/src/core/computeDeltaU.m)
- 학습에 쓰는 법: 좌굴·스냅스루처럼 하중 제어가 실패하는 파라미터 스윕 데이터를 만들 때 이전 해를 초기값으로 경로를 따라간다.
- 함정: 예측자 부호를 이전 수렴 증분과의 내적 또는 det(KT) 부호로 정해 경로 역행 방지

```
while discriminant_not_accepted && num_reductions < 10
  disc = cb^2 - 4 * ca * cc;
  if disc < 0
    incremArcLen = incremArcLen * .5;
```

