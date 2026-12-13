# facebookresearch/schedule_free

## Overview
An implementation of "The Road Less Scheduled". Momentum is replaced by three sequences: gradient point y=(1−β)z+βx, base step z←z−γ∇f(y), evaluation point x=weighted average (z). It claims to match or beat cosine/linear decay with no learning-rate schedule or end step specified. x is not stored but recovered from y and z, so memory equals the base optimizer.

## Speed claims
No quantitative numbers in the README (including the AlgoPerf submission).

## Techniques
### 1. Schedule-Free update (schedule-free-averaging, lr-warmup-weighted-averaging)
```python
weight = ((k+1)**r) * (lr_max**weight_lr_power); weight_sum += weight; ckp1 = weight/weight_sum
torch._foreach_lerp_(y, z, weight=ckp1)
torch._foreach_add_(y, grad_normalized, alpha=lr*(beta1*(1-ckp1)-1))
torch._foreach_sub_(z, grad_normalized, alpha=lr)
```
- The parameter buffer p is y during training. Two update lines combine the averaging update of x and the re-interpolation of y in one go.
- The averaging weight is multiplied by lr_max^power to reduce early contributions during warm-up.

### 2. Mode switching without storing x (interpolate-instead-of-store)
eval(): p.lerp_(z, 1−1/β1) goes y→x, train(): p.lerp_(z, 1−β1) goes x→y.

### 3. foreach path (multi-tensor-fused-optimizer-step)
The whole list is processed with _foreach_mul_/addcmul_/div/sqrt_/lerp_.

## Use in training
- Suits RL where the training length is unknown: calling eval() at any time gives the averaged weights.
- Removes schedule-related dimensions (decay type and length) from HPO.
- Pitfalls: BatchNorm recomputation, beta sensitivity, forgetting optimizer.train()/eval().

## Verification and measurement
test_schedulefree.py: compares the memory-saving version against the Reference version.

## Sources
- https://github.com/facebookresearch/schedule_free/blob/70785b53e778d0e872c0bbb75ff4ee54ee10c291/schedulefree/adamw_schedulefree.py
- https://github.com/facebookresearch/schedule_free/blob/70785b53e778d0e872c0bbb75ff4ee54ee10c291/README.md
- https://arxiv.org/abs/2405.15682
