# K-lane batched evaluation and batched tangent sweeps with per-lane accumulation order matching scalar for bitwise identity; lane width chosen by a cost model from tape shape (`lane-batched-bitwise-eval`)

- Category: `vectorization`
- Bottleneck: `memory-bandwidth`, `python-overhead`
- Repositories: 1

Also known as: K-lane batched evaluation and batched tangent sweep - per-lane accumulation order the same as scalar to guarantee bit-identity, with lane width chosen by a cost model from the tape shape

## Cases

### [pybamm-team/PyBaMM](../../analyses/pybamm-team__PyBaMM.md)

- Evidence: [packages/pybamm-rust/pybamm-core/src/eval_batch.rs · CompiledExpr::eval_batch](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/pybamm-core/src/eval_batch.rs), [packages/pybamm-rust/pybamm-core/src/tangent_batch.rs · run_tangent_batch / walk_costs](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/pybamm-core/src/tangent_batch.rs)
- Use in training: Process several time points and seed directions in one tape traversal while keeping results bit-identical to a single evaluation
- Pitfalls: The cost-model constants were tuned on an Apple M4 (comment) - the optimal width may differ on other CPUs

```
//! Lane-batched (K-wide) primal evaluator: slot i maps to lanes [i*k, (i+1)*k),
//! with results bitwise identical to k independent eval calls.
/// Per-lane arithmetic is width-independent, so a plan moves no bits, only time.
```

