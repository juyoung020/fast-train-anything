# Build linear A/B/C/D matrices from forward-difference (epsilon 0.01) Jacobians at the trim point (`fd-linearization-state-space`)

- Category: `differentiation`
- Bottleneck: `developer-time`
- Repositories: 1

Also known as: Build linear A/B/C/D matrices at the trim point from a forward-difference (epsilon 0.01) Jacobian

## Cases

### [DLR-AE/LoadsKernel](../../analyses/DLR-AE__LoadsKernel.md)

- Evidence: [loadskernel/solution_sequences.py · SolutionSequences.approx_jacobian](https://github.com/DLR-AE/LoadsKernel/blob/f7d90f147bce2492683b00fdadc3c007f15f09bd/loadskernel/solution_sequences.py)
- Use in training: Linearize nonlinear flight models for LQR, stability analysis, or fast linear surrogates.

