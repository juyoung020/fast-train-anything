# Self-scaling BFGS/Broyden (SSBFGS, SSBroyden) dense inverse Hessian + strong Wolfe (`self-scaled-quasi-newton`)

- Category: `gradient-based`
- Bottleneck: `ill-conditioning`, `iteration-count`
- Repositories: 1

Also known as: Self-scaled BFGS/Broyden (SSBFGS, SSBroyden) dense inverse Hessian + strong-Wolfe

## Cases

### [PINNeAPPle-Labs/PINNeAPPle](../../analyses/PINNeAPPle-Labs__PINNeAPPle.md)

- Evidence: [pinneapple_neural/trainer/self_scaled_qn.py · self_scaled_parameters](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/pinneapple_neural/trainer/self_scaled_qn.py), [pinneapple_neural/trainer/self_scaled_qn.py · SelfScaledQuasiNewton](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/pinneapple_neural/trainer/self_scaled_qn.py)
- Effect: claim: burgers final loss BFGS 4.25e-05 -> SSBroyden 2.76e-06, time 22621.9 s -> 543.1 s; source: benchmarks/_out/ssqn_paper_benchmarks.json; conditions: 5081-parameter MLP, reduced budget
- Use in training: In the finishing stage of small PINNs, system identification and policy distillation, lower the loss by several more orders of magnitude with SSBroyden after Adam.
- Pitfalls: H is a dense n×n, so only for small networks of a few thousand parameters (memory n^2)
- Pitfalls: The same file contains results where the loss reduction did not translate into an error (rel_l2) reduction

```
H_{k+1} = (1/tau) * (H - (H y)(H y)^T / (y.H y) + phi * v v^T) + s s^T / (y.s)
# s.H^{-1}s is never formed by inverting H: since s = -alpha H g, it equals -alpha s.g
if not (tau > 0 and math.isfinite(tau) and math.isfinite(phi)):
    return 1.0, 1.0  # fall back to plain BFGS for this step
```

