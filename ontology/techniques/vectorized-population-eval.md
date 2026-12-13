# Evaluate the whole population at once (vectorized Problem); elementwise via starmap/joblib/GPU runners (`vectorized-population-eval`)

- Category: `vectorization`
- Bottleneck: `python-overhead`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Evaluate the whole population at once (vectorized Problem), element-wise via starmap/joblib/GPU runners

## Cases

### [the-dual-space/pymoo](../../analyses/the-dual-space__pymoo.md)

- Evidence: [pymoo/core/problem.py · Problem._evaluate_vectorized / _evaluate_elementwise / elementwise_runner](https://github.com/the-dual-space/pymoo/blob/e0c04bd5ba420111d31662e624f2f43c53f10425/pymoo/core/problem.py), [docs/source/parallelization/gpu.md · GPU Acceleration](https://github.com/the-dual-space/pymoo/blob/e0c04bd5ba420111d31662e624f2f43c53f10425/docs/source/parallelization/gpu.md)
- Use in training: When finding policies and hyperparameters with evolution strategies, evaluate the whole population in one rollout of a batched environment.
- Pitfalls: JAX gives different results unless float64 is enabled (gpu.md IMPORTANT)
- Pitfalls: CPU<->GPU copy every generation - PCIe cost dominates if evaluation is light (inferred)

```
x = torch.from_numpy(x)
if torch.cuda.is_available(): x = x.cuda()
f = torch.sum(torch.pow(x, 2), dim=1)
out["F"] = f.detach().cpu().clone().numpy()
```

