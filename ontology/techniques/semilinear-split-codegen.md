# RHS 를 선형 A·x + 2차 xᵀBx + 나머지 C 로 분해해 IMEX/분할 적분기에 넘김 (`semilinear-split-codegen`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [SciML/ModelingToolkit.jl](../../analyses/SciML__ModelingToolkit.jl.md)

- 근거: [src/systems/codegen.jl · calculate_semiquadratic_form](https://github.com/SciML/ModelingToolkit.jl/blob/a874c9604e6d7a5feb800c4f8a262ea8686bcff3/src/systems/codegen.jl), [src/problems/semilinearodeproblem.jl · SemilinearODEProblem](https://github.com/SciML/ModelingToolkit.jl/blob/a874c9604e6d7a5feb800c4f8a262ea8686bcff3/src/problems/semilinearodeproblem.jl)
- 학습에 쓰는 법: 선형 강성 부분만 암시적으로, 비선형 부분은 명시적으로 푸는 분할 적분으로 큰 dt 를 쓰게 해 시뮬 스텝 수를 줄인다.
- 함정: A·B 를 상수 행렬 파라미터로 넣고 DiffCache 를 추가 파라미터로 둔다 — AD 와 함께 쓰려면 PreallocationTools 캐시 필요

```
# row_i(A) x + x^T B_i x + C_i
A, B, x2, C = semiquadratic_form(rhss, dvs)
```

