# Assemble narrow rows with forward tangents and wide Jacobian rows with reverse mode (adjoint, SSA tape) (`forward-reverse-mode-selection`)

- Category: `differentiation`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: Assemble narrow rows by forward tangent and wide Jacobian rows by reverse mode (adjoint, SSA tape)

## Cases

### [pybamm-team/PyBaMM](../../analyses/pybamm-team__PyBaMM.md)

- Evidence: [packages/pybamm-rust/pybamm-core/src/adjoint.rs · reverse VJP row assembly](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/pybamm-core/src/adjoint.rs), [packages/pybamm-rust/pybamm-core/src/tangent.rs · forward tangent](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/pybamm-core/src/tangent.rs), [packages/pybamm-rust/pybamm-core/src/row_extract.rs · extracting wide output rows as independent scalar expressions](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/pybamm-core/src/row_extract.rs)
- Use in training: In differentiable sims, choose JVP/VJP by input and output width
- Pitfalls: The zero-handling rules for the denominators of sqrt, hypot and fractional pow are matched so both modes give the same values

```
//! Reverse-mode (VJP) assembly of dense Jacobian rows.
//! Tapes use a no-reuse (SSA) layout so every operand slot is a stable value-tape offset
```

