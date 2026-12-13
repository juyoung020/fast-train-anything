# Fold Jacobian entries proven independent of (t, y, ẏ, inputs) into compile-time constants, skipped at each evaluation (`const-jacobian-entry-folding`)

- Category: `differentiation`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: Jacobian elements proven independent of (t, y, y-dot, inputs) are folded into constants at compile time and excluded from every evaluation

## Cases

### [pybamm-team/PyBaMM](../../analyses/pybamm-team__PyBaMM.md)

- Evidence: [packages/pybamm-rust/pybamm-core/src/const_entries.rs · const_entries](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/pybamm-core/src/const_entries.rs)
- Use in training: Compute constant blocks only once in discretized-PDE Jacobians with many linear terms
- Pitfalls: A non-finite constant factor may be folded away (the original sweep gives NaN) - stated in the docs

```
//! Jacobian entries a compile pass proves independent of (t, y, y_dot, inputs).
```

