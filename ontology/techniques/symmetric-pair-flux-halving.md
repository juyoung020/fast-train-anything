# 대칭 2점 플럭스로 절반만 계산 + 대각 생략 (`symmetric-pair-flux-halving`)

- 분류: `problem-structure`
- 병목: `compute-bound`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [trixi-framework/Trixi.jl](../../analyses/trixi-framework__Trixi.jl.md)

- 근거: [src/solvers/dgsem_tree/dg_2d.jl · flux_differencing_kernel!](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/solvers/dgsem_tree/dg_2d.jl)
- 학습에 쓰는 법: 쌍 상호작용(충돌·인력·상대 관측)은 대칭성으로 한 번 계산해 양쪽에 반영

```
# All diagonal entries of `derivative_split` are zero. ... we use the symmetry
# of the `volume_flux` to save half of the possible two-point flux computations.
for ii in (i + 1):nnodes(dg)
    flux1 = volume_flux(u_node, u_node_ii, 1, equations)
    multiply_add_to_node_vars!(du, alpha * derivative_split[i, ii], flux1, ..., i, j, element)
    multiply_add_to_node_vars!(du, alpha * derivative_split[ii, i], flux1, ..., ii, j, element)
```

