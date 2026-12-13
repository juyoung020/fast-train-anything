# HQQ: calibration-free zero-point update via half-quadratic alternating optimization with lp (p<1) shrinkage, 20 iterations, β scaled by κ (`hqq-zero-point-shrinkage`)

- Category: `quantization`
- Bottleneck: `correctness-risk`, `preprocessing-cost`
- Repositories: 1

Also known as: HQQ — without calibration data, update zero point 20 times via half-quadratic alternating optimization with an lp (p<1) norm shrinkage operator, growing β by κ each step

## Cases

### [huggingface/optimum-quanto](../../analyses/huggingface__optimum-quanto.md)

- Evidence: [optimum/quanto/tensor/optimizers/hqq_optimizer.py · shrink_lp_op / HqqOptimizer.optimize](https://github.com/huggingface/optimum-quanto/blob/d0b252b64a93df68594cf8674818df509737c77b/optimum/quanto/tensor/optimizers/hqq_optimizer.py)
- Use in training: Data-free zero-point optimization to immediately low-bit a trained policy without calibration rollouts
- Pitfalls: Host sync every iteration via float(torch.abs(base - base_q).mean()) — increases quantization time for large models (estimated)

```
return torch.sign(x) * torch.nn.functional.relu(
    torch.abs(x) - (1.0 / beta) * torch.pow(torch.abs(x), lp_norm - 1))
e = shrink_lp_op(error, beta, self.lp_norm)
hqq_shift = torch.mean(base_q._data * scale - (base - e), axis=mean_axis, keepdim=True)
beta *= self.kappa
```

