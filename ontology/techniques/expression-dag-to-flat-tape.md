# Lower an expression DAG (arena, u32 ids, child<parent invariant) to a fixed-size instruction tape + one scratch buffer + constant pool and interpret (`expression-dag-to-flat-tape`)

- Category: `codegen`
- Bottleneck: `memory-bandwidth`, `python-overhead`
- Repositories: 1

Also known as: Interpret by lowering the expression DAG (arena, u32 ids, child<parent invariant) into a fixed-size instruction tape + a single scratch buffer + a constant pool

## Cases

### [pybamm-team/PyBaMM](../../analyses/pybamm-team__PyBaMM.md)

- Evidence: [packages/pybamm-rust/pybamm-core/src/lib.rs · crate doc (Build/Rewrite/Differentiate/Lower/Evaluate/Assemble)](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/pybamm-core/src/lib.rs), [packages/pybamm-rust/pybamm-core/src/ir/mod.rs · TypedIr / Slot / ConstPool](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/pybamm-core/src/ir/mod.rs), [packages/pybamm-rust/pybamm-core/src/arena.rs · Arena / NodeId](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/pybamm-core/src/arena.rs)
- Use in training: For environments that write rewards, observations and dynamics as symbolic expressions, lower them to a flat tape (or CUDA kernel) instead of Python tree traversal
- Pitfalls: Simplification must not change result bits -> checked on real models with test_residual_bit_exactness
- Pitfalls: zero_propagate turns places that were originally NaN, such as 0*inf, into 0 (stated in the module docs)

```
//! 1. Build: the bindings allocate nodes into an arena, sharing subexpressions by id.
//! 2. Rewrite: simplify(), zero_propagate(), cse() and dce().
//! 4. Lower: ir flattens the DAG into fixed-size instructions over one scratch buffer.
```

