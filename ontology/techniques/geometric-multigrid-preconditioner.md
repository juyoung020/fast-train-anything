# 옥트리 기하 멀티그리드(Chebyshev-블록 Jacobi 평활) PCG (`geometric-multigrid-preconditioner`)

- 분류: `linear-algebra`
- 병목: `algorithmic-complexity`, `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [LuoXueling/MechFoundry](../../analyses/LuoXueling__MechFoundry.md)

- 근거: [src/warp_wrapper/core/gmg.py · GMGHierarchy, GMGHierarchy.update_values](https://github.com/LuoXueling/MechFoundry/blob/5eced5ab9c72b147e44f35c471da7c54415e564e/src/warp_wrapper/core/gmg.py)
- 효과: claim: AMGX 대비 뉴턴 반복당 2–10배; source: https://github.com/LuoXueling/MechFoundry/pull/4; conditions: RTX A6000, 옥트리 메쉬
- 학습에 쓰는 법: PDE 기반 환경(유체·구조) 스텝 안 선형 풀이는 문제 기하를 아는 멀티그리드로 반복 수를 메쉬 크기와 무관하게 만든다.
- 함정: 약한 레벨 건너뛰기는 경계가 등급화된 상자에서 반복 수가 깊이에 따라 늘어 기본 꺼짐
- 함정: float32 에서는 미세 행렬이 반올림 수준에서만 대칭이라 flexible CG(fcg) 안전장치 제공

```
A_c = R A P ... bsr_mm run once in "compact" mode to find the patterns (the symbolic
phase); every later update_values reruns them in "masked" mode on the stored patterns,
which is a pure gather with no sort and no atomics.
```

