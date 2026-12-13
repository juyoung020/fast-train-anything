# Sparsity pattern once per mesh, atomic-free assembly writing only values each Newton iteration (`values-only-fixed-pattern-assembly`)

- Category: `thread-sync-reduction`
- Bottleneck: `algorithmic-complexity`, `correctness-risk`, `lock-contention`, `memory-roundtrip`
- Repositories: 1

Also known as: Atomic-free assembly with sparsity pattern built once per mesh and only values written per Newton iteration

## Cases

### [LuoXueling/MechFoundry](../../analyses/LuoXueling__MechFoundry.md)

- Evidence: [src/warp_wrapper/core/fast_assembly.py · TangentPattern.from_mesh_cache, _gather_lists, _tangent_kernels](https://github.com/LuoXueling/MechFoundry/blob/5eced5ab9c72b147e44f35c471da7c54415e564e/src/warp_wrapper/core/fast_assembly.py)
- Effect: claim: depth-8 tangent assembly 1.35 s -> 0.03 s; source: https://github.com/LuoXueling/MechFoundry/pull/4; conditions: RTX A6000
- Use in training: In differentiable-sim or FEM-based training envs where per-step matrix assembly is the bottleneck, separate structure (pattern) from values to eliminate COO, sorting, and atomics and make results bitwise reproducible.
- Pitfalls: Value-based zero-block pruning changes the pattern and breaks the previous scatter map; build the pattern only from connectivity
- Pitfalls: Unsupported configs automatically fall back to fem.integrate and log the reason in one line

```
K.values <- 0
qp kernel      one thread per (element, QP)
element kernel one thread per (element, corner pair a <= b)
gather kernel  one thread per block r <= c of K: the element blocks summed
               in a fixed order, written to (r, c) and, transposed, to (c, r).
No atomics are used, so K is reproducible bit for bit from run to run and exactly symmetric.
```

