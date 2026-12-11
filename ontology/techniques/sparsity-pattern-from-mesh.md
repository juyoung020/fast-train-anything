# 메시 이웃 관계로 Jacobian 희소 패턴을 직접 만들어 jac_prototype 으로 전달 (`sparsity-pattern-from-mesh`)

- 분류: `linear-algebra`
- 병목: `algorithmic-complexity`, `memory-capacity`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: 3중대각 Jacobian 패턴을 nnz 개수로 사전 할당해 jac_prototype 으로 / 메시 이웃 관계로 Jacobian 희소 패턴을 직접 만들어 jac_prototype 으로 전달

## 사례

### [SciML/FiniteVolumeMethod.jl](../../analyses/SciML__FiniteVolumeMethod.jl.md)

- 근거: [src/solve.jl · jacobian_sparsity](https://github.com/SciML/FiniteVolumeMethod.jl/blob/c763fd3f7d1ada547265ed1484e128c2537cd6de/src/solve.jl)
- 학습에 쓰는 법: 암시적 적분·뉴턴 풀이가 있는 시뮬에서 구조로 희소 패턴을 넘겨 유한차분/AD Jacobian 색칠(coloring)로 비용을 줄인다.
- 함정: 연립계(N 변수)는 노드 블록 N×N 을 모두 채움 — 변수 결합이 약해도 밀집 블록

```
sizehint!(I, 6n) # points have, on average, six neighbours in a DelaunayTriangulation
for j in get_neighbours(tri, i) ... push!(I, i); push!(J, j)
return sparse(I, J, V)
```

### [SciML/FiniteVolumeMethod1D.jl](../../analyses/SciML__FiniteVolumeMethod1D.jl.md)

- 근거: [src/equations.jl · jacobian_sparsity](https://github.com/SciML/FiniteVolumeMethod1D.jl/blob/a6e46229a6f9263e4bb2fe26836c2d5106d45ec3/src/equations.jl), [src/solve.jl · SciMLBase.ODEProblem](https://github.com/SciML/FiniteVolumeMethod1D.jl/blob/a6e46229a6f9263e4bb2fe26836c2d5106d45ec3/src/solve.jl)
- 학습에 쓰는 법: 1D 사슬 구조(케이블·관로) 시뮬은 3중대각 패턴을 넘겨 암시적 솔버가 O(n) 풀이를 쓰게 한다.

```
num_nnz = 3(length(pts) - 2) + 4 # 3 neighbours for each interior node, 2 from each boundary node
f = ODEFunction{true, S}(pde_odes!; jac_prototype = jac_prototype)
```

