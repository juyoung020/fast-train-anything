# Directly solve a separable Poisson operator with horizontal FFT + vertical tridiagonal (Thomas, lax.scan) (`separable-fft-tridiagonal-poisson`)

- Category: `problem-structure`
- Bottleneck: `ill-conditioning`, `iteration-count`
- Repositories: 1

Also known as: Direct solve of the separable Poisson operator via horizontal FFT + vertical tridiagonal (Thomas, lax.scan)

## Cases

### [dynamicslab/hydrogym](../../analyses/dynamicslab__hydrogym.md)

- Evidence: [hydrogym/jax/solvers/channel_fd.py · _DirectPoisson.solve, _DirectPoisson._tridiag](https://github.com/dynamicslab/hydrogym/blob/11cf5773b7c39cdf866bc8caf385a0612337ec07/hydrogym/jax/solvers/channel_fd.py)
- Effect: claim: about 10-20x vs BiCGStab; source: hydrogym/jax/solvers/channel_fd.py; conditions: default fp32 direct vs BiCGStab
- Use in training: For periodic-boundary grid fluid/heat sims, use FFT direct solve instead of iterative solvers for fixed cost and fp32 stability
- Pitfalls: Singular zero mode (constant null space) handled separately (row-replaced inverse + compatibility condition on pinned value)
- Pitfalls: Iterative BiCGStab breaks down in fp32 → that combination is rejected outright

```
rhat = jnp.fft.fft2(r, axes=(0, 1))
d = self.diag0[None, None, :] + self.lam[:, :, None]
sol = self._tridiag(d, rhat)
zero_mode = self.tz_inv @ rhat[0, 0, :].at[0].set(0.0)
```

