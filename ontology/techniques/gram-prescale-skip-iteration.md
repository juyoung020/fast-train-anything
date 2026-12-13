# Prescale by Gram matrix row norms (AOL) and reuse that Gram in the first iteration: 5 iterations to 4 (`gram-prescale-skip-iteration`)

- Category: `optimizer-design`
- Bottleneck: `compute-bound`, `iteration-count`
- Repositories: 2

Also known as: AOL first-iteration rescale (inverse sqrt of row sums) to cut NS iterations / Pre-scale by Gram-matrix row norms (AOL) and reuse that Gram in the first iteration, going from 5 to 4 iterations

## Cases

### [google-deepmind/optax](../../analyses/google-deepmind__optax.md)

- Evidence: [optax/contrib/_muon.py · _aol_first_newton_schulz_iteration](https://github.com/google-deepmind/optax/blob/c285edbf5f66c6a99758dda3e8a75513b6dd1cc5/optax/contrib/_muon.py)
- Use in training: Cut NS to 4 iterations.

### [microsoft/dion](../../analyses/microsoft__dion.md)

- Evidence: [dion/newton_schulz_triton.py · newton_schulz_triton_fast](https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/newton_schulz_triton.py)
- Use in training: Saves one orthogonalization GEMM round (about 20%).
- Pitfalls: Coefficients are a 4-step polynomial found by a genetic algorithm (flash-newton-schulz) - do not mix with the 5-step coefficients

```
ns_line_1(X, out=A)
s = torch.rsqrt(torch.clamp_min(A.abs().sum(dim=-1), min=eps))
X = X * s.unsqueeze(-1)
A = A * s.unsqueeze(-1) * s.unsqueeze(-2)   # reuse the Gram without recomputing it
```

