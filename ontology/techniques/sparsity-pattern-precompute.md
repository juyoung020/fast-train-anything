# 요소 연결로 야코비안·관성 희소 패턴을 미리 만들어 재사용 (`sparsity-pattern-precompute`)

- 분류: `sparsity`
- 병목: `algorithmic-complexity`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [luizpancini/AeroBeams.jl](../../analyses/luizpancini__AeroBeams.jl.md)

- 근거: [src/Problem.jl · initialize_jacobian_sparsity_pattern / initialize_inertia_sparsity_pattern](https://github.com/luizpancini/AeroBeams.jl/blob/285efa818b70a610ab5d2fcfbece14340ec4bb72/src/Problem.jl)
- 학습에 쓰는 법: 암시적 적분 스텝의 야코비안 구조가 고정이면 희소 패턴을 한 번 만들고 값만 채운다

