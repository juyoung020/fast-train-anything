# 비선형계를 강연결성분(SCC) 블록으로 쪼개 순차 풀이 (`scc-block-nonlinear-solve`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`, `ill-conditioning`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [SciML/ModelingToolkit.jl](../../analyses/SciML__ModelingToolkit.jl.md)

- 근거: [src/problems/sccnonlinearproblem.jl · CacheWriter / subset_system](https://github.com/SciML/ModelingToolkit.jl/blob/a874c9604e6d7a5feb800c4f8a262ea8686bcff3/src/problems/sccnonlinearproblem.jl)
- 학습에 쓰는 법: 초기화·트림(trim)·정상상태 풀이를 매 에피소드 리셋마다 할 때 큰 뉴턴 한 번 대신 작은 블록 여러 개로 풀어 리셋 비용을 줄인다.
- 함정: 앞 블록 해를 뒤 블록이 쓰므로 캐시 버퍼(p.caches)에 복사하는 코드가 추가로 생성된다 — 블록이 아주 작으면 오버헤드가 이득을 넘을 수 있음(추정)

```
# Subset a system to have only the given unknowns `vscc` and equations `escc`.
# available_vars: variables precomputed ... useful for SCC decomposition.
```

