# Trim coupled with iterative CFD uses large FD steps (epsfcn 1e-3 (`noisy-solver-fd-trim-settings`)

- Category: `convergence-control`
- Bottleneck: `iteration-count`, `numerical-drift`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Trim coupled with iterative CFD uses a large FD step (epsfcn 1e-3, signal-to-noise), loose tolerance (xtol 1e-3, accumulated residual) and a small first step (factor 0.1)

## Cases

### [DLR-AE/LoadsKernel](../../analyses/DLR-AE__LoadsKernel.md)

- Evidence: [loadskernel/solution_sequences.py · SolutionSequences.iterative_trim](https://github.com/DLR-AE/LoadsKernel/blob/f7d90f147bce2492683b00fdadc3c007f15f09bd/loadskernel/solution_sequences.py)
- Use in training: When finding trims/gradients over noisy sims (iterative solvers, stochastic elements), make the FD step larger than the noise and match tolerance to residual level.
- Pitfalls: Default FD step (near machine precision) on a function with an iterative interior gives gradients that are pure noise

```
so.fsolve(
    equations.eval_equations_iteratively, xfree_0, args=(0.0, 'trim'),
    full_output=True, epsfcn=1.0e-3, xtol=1.0e-3, factor=0.1)
```

