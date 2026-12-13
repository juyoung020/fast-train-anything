# Scoped fp32 matmul precision per op: highest for eigenvalue-sensitive ops, high (TF32) for accumulation, bf16 for Newton-Schulz (`matmul-precision-scoped`)

- Category: `precision`
- Bottleneck: `numerical-drift`, `tensor-core-underuse`
- Repositories: 1

Also known as: Per-op fp32 matmul precision scoping - highest for eigenvalue-sensitive ops, high (TF32) for accumulation, bf16 for NS

## Cases

### [NVIDIA-NeMo/Emerging-Optimizers](../../analyses/NVIDIA-NeMo__Emerging-Optimizers.md)

- Evidence: [emerging_optimizers/utils/eig.py · orthogonal_iteration](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/4679f85cc89645dccaf207254df7200b24d2c342/emerging_optimizers/utils/eig.py), [emerging_optimizers/shampoo/soap_v3.py · step](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/4679f85cc89645dccaf207254df7200b24d2c342/emerging_optimizers/shampoo/soap_v3.py), [docs/primer/gradient_spike/tf32-eigval-precision-loss.md · TF32 Q^T L Q precision loss](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/4679f85cc89645dccaf207254df7200b24d2c342/docs/primer/gradient_spike/tf32-eigval-precision-loss.md)
- Use in training: For second-order optimizers and covariance computation, use fp32 highest only for precision-sensitive parts and tensor-core precision for the rest.
- Pitfalls: Computing diag(QᵀLQ) in TF32 on a spectrum with 7 orders of dynamic range corrupts small eigenvalues - documented as a cause of SOAP gradient spikes
- Pitfalls: With precision='medium', PyTorch has no fp32 I/O + bf16 compute kernel, so it explicitly converts to bf16 and back

```
with utils.fp32_matmul_precision("highest"):
    eigvals = conjugate(kronecker_factor, Q, diag=True)
```

