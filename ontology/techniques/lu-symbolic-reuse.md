# Reuse symbolic analysis of sparse LU (lu! reuse_symbolic=true); refactor from scratch when structure changes (`lu-symbolic-reuse`)

- Category: `linear-algebra`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: Reuse symbolic analysis of sparse LU (lu! reuse_symbolic=true), refactor from scratch when structure changes

## Cases

### [luizpancini/AeroBeams.jl](../../analyses/luizpancini__AeroBeams.jl.md)

- Evidence: [src/SystemSolver.jl · factorize_jacobian!](https://github.com/luizpancini/AeroBeams.jl/blob/285efa818b70a610ab5d2fcfbece14340ec4bb72/src/SystemSolver.jl)
- Use in training: When solving sparse systems of the same structure every sim step, cache the symbolic factorization (ordering) and repeat only the numeric factorization
- Pitfalls: Structure changes raise ArgumentError -> must fall back to full refactorization

```
lu!(luCache, J; check=check, reuse_symbolic=true)
catch e
    e isa ArgumentError || rethrow()
    # Symbolic analysis failed (jacobian structure changed), recompute LU factorization from scratch
    luCache = lu(J; check=check)
```

