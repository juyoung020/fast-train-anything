# Step N discretized linear state-space systems at once with torch batched matmul (`torch-batched-linear-env`)

- Category: `env-vectorization`
- Bottleneck: `pcie-transfer`, `python-overhead`
- Repositories: 1

Also known as: Step N discretized linear state-space models simultaneously with torch batched matmul

## Cases

### [TensorAeroSpace/TensorAeroSpace](../../analyses/TensorAeroSpace__TensorAeroSpace.md)

- Evidence: [tensoraerospace/envs/b747_vec_torch.py · ImprovedB747VecEnvTorch.step](https://github.com/TensorAeroSpace/TensorAeroSpace/blob/c4def9bda8035ec6996ed1a92bf63e14f0f4954e/tensoraerospace/envs/b747_vec_torch.py)
- Use in training: Discretize a linearized vehicle model once with cont2discrete and attach the environment step inside the PPO loop as a GPU-resident batched matmul.
- Pitfalls: Applies only to linear models. The nonlinear F-16 environment still makes scalar scipy RegularGridInterpolator calls
- Pitfalls: Observations are pre-normalized to [-1,1] so PPO's obs normalization can be turned off (docstring)

```
Ad, Bd, _, _, _ = cont2discrete((A, B, C, D), self.dt)
self.Ad = torch.as_tensor(Ad.astype(np.float32), device=self.device)
...
x_next = x @ self.Ad.T + u_rad @ self.Bd.T  # (N, 4)
```

