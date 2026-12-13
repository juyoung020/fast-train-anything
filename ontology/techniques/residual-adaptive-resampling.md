# Residual-based adaptive refinement (RAR) + periodic collocation resampling (PDEPointResampler) (`residual-adaptive-resampling`)

- Category: `training-loop`
- Bottleneck: `iteration-count`, `sample-efficiency`
- Repositories: 3

Also known as: R3 collocation resampling that keeps high-residual points and redraws the rest (count fixed) / Resample collocation points with probability proportional to squared residual mixed with a uniform component (RAR)

## Cases

### [PINA-org/PINA](../../analyses/PINA-org__PINA.md)

- Evidence: [pina/_src/callback/refinement/r3_refinement.py · R3Refinement.sample](https://github.com/PINA-org/PINA/blob/cd5143bcc93e36525a7393e7bc64daedcddf8787/pina/_src/callback/refinement/r3_refinement.py)
- Use in training: Applies as is to curricula that keep high-loss (failure-rate) initial conditions and scenarios in the training pool and redraw the rest
- Pitfalls: Fixing the point count at the initial number keeps memory and batch shape (prevents recompilation and reallocation)
- Pitfalls: Full residual evaluation cost every sample_every epochs

```
mask = (residuals >= residuals.mean()).flatten()
high_residual_pts = current_points[mask]
num_new_pts = max(num_old_points - len(high_residual_pts), 0)
samples = domain.sample(num_new_pts, "random").to(device)
```

### [PINNeAPPle-Labs/PINNeAPPle](../../analyses/PINNeAPPle-Labs__PINNeAPPle.md)

- Evidence: [pinneapple_neural/trainer/collocation.py · AdaptiveCollocationSampler._resample](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/pinneapple_neural/trainer/collocation.py)
- Effect: claim: can halve the number of epochs needed to reach a target accuracy (cited from the literature); source: pinneapple_neural/trainer/collocation.py; conditions: sharp-gradient problems
- Use in training: Sample RL initial-condition and curriculum pools proportional to TD error/failure rate mixed with uniform (same structure as prioritized resampling).
- Pitfalls: Without the uniform component (1-α) it collapses to a single point
- Pitfalls: Sampling happens in NumPy (host), so the residual is copied to the host during GPU training (inferred)

```
p_i = α · r_i² / Σ r_j²  +  (1-α) / N_pool
idx_res = np.random.choice(self._n_pool, size=n_res, replace=False, p=p)
remaining = np.setdiff1d(np.arange(self._n_pool), idx_res, assume_unique=True)
```

### [lululxvi/deepxde](../../analyses/lululxvi__deepxde.md)

- Evidence: [deepxde/callbacks.py · PDEPointResampler](https://github.com/lululxvi/deepxde/blob/01a6e087953a2587313c42b4805a0ddcd42df1b5/deepxde/callbacks.py), [README.md · residual-based adaptive sampling](https://github.com/lululxvi/deepxde/blob/01a6e087953a2587313c42b4805a0ddcd42df1b5/README.md)
- Use in training: Place more samples in high-error regions (of state space) to raise accuracy in the same number of steps — same idea as prioritized reset distributions in RL.
- Pitfalls: Short resampling periods conflict with the state of deterministic optimizers like L-BFGS (estimate)

