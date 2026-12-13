# Compute uncertainty gradients for all query points at once with analytic formulas + einsum (`analytic-gradient-vectorized`)

- Category: `vectorization`
- Bottleneck: `python-overhead`
- Repositories: 1

Also known as: Compute uncertainty gradients for all query points at once with closed form + einsum

## Cases

### [DLR-RM/CAPOF](../../analyses/DLR-RM__CAPOF.md)

- Evidence: [capof/gp_scikit.py · epistemic_gradient](https://github.com/DLR-RM/CAPOF/blob/ed0df49f32c5d6494a8a5a886d652e7f86844be7/capof/gp_scikit.py)
- Use in training: Compute gradients of auxiliary policy terms (uncertainty avoidance etc.) in closed form in batch instead of autodiff to meet real-time control rates.
- Pitfalls: Only the RBF kernel is implemented

```
weighted_diff = K_trans[:, :, None] * (X[:, None, :] - self.X_train_[None, :, :])
K_grad = -np.einsum("ij,njt->nit", np.diag(length_scale ** (-2)), weighted_diff.transpose(0, 2, 1))
epistemic_grad = -2 * K_grad @ beta
```

