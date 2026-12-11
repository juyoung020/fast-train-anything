# 희소 LU의 기호 분석을 재사용(lu! reuse_symbolic=true), 구조가 바뀌면 처음부터 재분해 (`lu-symbolic-reuse`)

- 분류: `linear-algebra`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [luizpancini/AeroBeams.jl](../../analyses/luizpancini__AeroBeams.jl.md)

- 근거: [src/SystemSolver.jl · factorize_jacobian!](https://github.com/luizpancini/AeroBeams.jl/blob/285efa818b70a610ab5d2fcfbece14340ec4bb72/src/SystemSolver.jl)
- 학습에 쓰는 법: 시뮬 스텝마다 같은 구조의 희소 시스템을 풀면 기호 분해(순서화)를 캐시해 수치 분해만 반복한다
- 함정: 희소 구조가 바뀌면 ArgumentError → 전체 재분해로 대체해야 한다

```
lu!(luCache, J; check=check, reuse_symbolic=true)
catch e
    e isa ArgumentError || rethrow()
    # Symbolic analysis failed (jacobian structure changed), recompute LU factorization from scratch
    luCache = lu(J; check=check)
```

