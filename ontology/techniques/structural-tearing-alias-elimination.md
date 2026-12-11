# 구조 변환(별칭 제거·tearing·지표 축소)으로 미지수 수를 줄인 뒤 코드 생성 (`structural-tearing-alias-elimination`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`, `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [SciML/ModelingToolkit.jl](../../analyses/SciML__ModelingToolkit.jl.md)

- 근거: [src/structural_transformation/symbolics_tearing.jl · LinearBlockTearing](https://github.com/SciML/ModelingToolkit.jl/blob/a874c9604e6d7a5feb800c4f8a262ea8686bcff3/src/structural_transformation/symbolics_tearing.jl), [src/systems/alias_elimination.jl · alias_elimination](https://github.com/SciML/ModelingToolkit.jl/blob/a874c9604e6d7a5feb800c4f8a262ea8686bcff3/src/systems/alias_elimination.jl), [src/structural_transformation/pantelides.jl · pantelides!](https://github.com/SciML/ModelingToolkit.jl/blob/a874c9604e6d7a5feb800c4f8a262ea8686bcff3/src/structural_transformation/pantelides.jl)
- 학습에 쓰는 법: 물리 시뮬을 학습 환경으로 쓸 때 DAE 를 그대로 적분하지 말고 구조 변환으로 상태 수를 줄인 ODE 를 만든 뒤 그 RHS 를 코드 생성해 스텝 비용을 낮춘다.
- 함정: 큰 선형 SCC 를 tearing 하면 재귀식의 조건수가 블록 크기에 지수적으로 나빠진다 → LinearBlockTearing 이 큰 선형 블록은 풀지 않고 그대로 비선형 풀이기에 넘긴다

```
# every strongly connected component with more than `max_linear_scc_tearing`
# equations, all of which are linear ... is left untorn. Tearing such a block
# ... conditioning degrades exponentially with the block size
```

