# 선형 PDE 는 du/dt=Au+b 를 미리 조립해 MatrixOperator 로(우변 함수 호출 제거) (`linear-problem-matrix-operator`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`, `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [SciML/FiniteVolumeMethod.jl](../../analyses/SciML__FiniteVolumeMethod.jl.md)

- 근거: [src/specific_problems/diffusion_equation.jl · DiffusionEquation](https://github.com/SciML/FiniteVolumeMethod.jl/blob/c763fd3f7d1ada547265ed1484e128c2537cd6de/src/specific_problems/diffusion_equation.jl), [src/specific_problems/abstract_templates.jl · triangle_contributions! / boundary_edge_contributions!](https://github.com/SciML/FiniteVolumeMethod.jl/blob/c763fd3f7d1ada547265ed1484e128c2537cd6de/src/specific_problems/abstract_templates.jl)
- 학습에 쓰는 법: 환경 동역학이 선형(또는 선형 부분)이면 행렬을 한 번 조립해 스텝을 SpMV 하나로 만든다. 아핀 항은 상태에 1 을 붙여 흡수.
- 함정: 해에 여분 성분이 붙음(sol[begin:end-1,:])
- 함정: 조립을 밀집 (n+1)² 배열로 한 뒤 sparse() — 메모리 O(n²)(반면교사)

```
Afull = zeros(n + 1, n + 1)
A = @views Afull[begin:(end - 1), begin:(end - 1)]
b = @views Afull[begin:(end - 1), end]
A_op = MatrixOperator(sparse(Afull))   # u 에 1 을 덧붙여 b 를 A 안에 흡수
```

