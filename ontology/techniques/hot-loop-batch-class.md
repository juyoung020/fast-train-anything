# FnBatch class that hands the item array to Rust once and keeps it; run/rank execute on all cores via rayon par_iter (`hot-loop-batch-class`)

- Category: `cpu-parallel`
- Bottleneck: `launch-overhead`, `python-overhead`
- Repositories: 1

Also known as: Generate an FnBatch class that hands the item array to Rust once and keeps it; run/rank execute on all cores via rayon par_iter

## Cases

### [erkamyaman/rust-anything](../../analyses/erkamyaman__rust-anything.md)

- Evidence: [src/codegen_batch.rs · par_iter generation](https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/codegen_batch.rs)
- Effect: claim: Fuse.js 50,000 strings 32x (all cores), 5.3x (1 core); source: README.md; conditions: batch class
- Use in training: Replace per-entity Python function calls with one batched call to eliminate boundary crossings (same principle as vmap / one kernel launch on GPU)
- Pitfalls: Caller must build the batch once, not per query
- Pitfalls: In JS, Array.from(order, fn) costs 20x a plain loop

