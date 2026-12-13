# Disk-cache jax.export serialized artifacts keyed by symbolic AST structural hash (`aot-export-structural-hash-cache`)

- Category: `jit-compilation`
- Bottleneck: `developer-time`, `recompilation`
- Repositories: 1

Also known as: Disk-cache jax.export serialized artifacts keyed by the symbolic AST structure hash

## Cases

### [OpenSCvx/OpenSCvx](../../analyses/OpenSCvx__OpenSCvx.md)

- Evidence: [openscvx/utils/caching.py · get_solver_cache_paths / get_solve_batched_cache_path / hash_value_into](https://github.com/OpenSCvx/OpenSCvx/blob/ea57f6f982c57c7576e7d9d1b820efdafc58d19d/openscvx/utils/caching.py), [docs/UnderTheHood/batching_jit_grad.md · solve_batched (save_compiled=True)](https://github.com/OpenSCvx/OpenSCvx/blob/ea57f6f982c57c7576e7d9d1b820efdafc58d19d/docs/UnderTheHood/batching_jit_grad.md)
- Use in training: Cut the XLA compile cost each process pays to once on first run with a serialized cache keyed by problem-structure hash (shorter multi-worker training startup)
- Pitfalls: jax.export has no outer-vmap rule, so exported artifacts cannot be vmapped again -> apply the batch axis inside the library before export (solve_batched)
- Pitfalls: User functions (BYOF) must be hashed down to bytecode so stale caches are not read by mistake

```
problem_hash = hash_symbolic_problem(symbolic_problem)
final_hasher.update(f"dt:{dt}".encode())
final_hasher.update(_hash_byof(byof))
dis_solver_file = solver_dir / f"compiled_discretization_solver_{final_hash}.jax"
```

