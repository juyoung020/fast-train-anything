# lucidrains/lion-pytorch

## Overview
A PyTorch implementation of Lion (EvoLved Sign Momentum, Google Brain 2023). Update = sign(β1·m + (1−β1)·g), momentum m ← β2·m + (1−β2)·g. The state is only m (half of Adam's). Basic (lion_pytorch.py), foreach, Triton fused kernel, Cautious variant.

## Speed claims
None (the README is mostly anecdotes).

## Techniques
### 1. Sign update (sign-momentum-update)
All components have the same magnitude ±lr → the update RMS is large, so lr is 1/3~1/10 of AdamW's. Half the state memory.

### 2. Triton single-pass fused kernel (fused-optimizer-kernel)
```python
p = p * (1 - lr * wd)
diff = exp_avg - grad
update = diff * beta1 + grad            # = lerp(exp_avg, grad, 1-β1)
update_sign = tl.where(update > 0, -lr, lr)
p = p + update_sign * (update != 0)     # preserves sign(0)=0
exp_avg = diff * beta2 + grad           # reuses diff
```
- 3 reads (p, g, m), 2 writes (p, m): minimal bytes per element. BLOCK_SIZE 128 (4 warps)/1024 (8 warps) autotuned.
- **Pitfall**: autotuning an in-place update kernel runs it for each candidate, updating the parameters several times → restore with restore_value.

### 3. Cautious mask (cautious-update-mask)
Only components with (update·grad)>0 are applied fully, and the rest are scaled by cautious_factor.

## Use in training
In large-batch pretraining it saves memory and bandwidth as an Adam replacement. According to the README, there are negative results in RL and small batches, so confirm with A/B.

## Sources
- https://github.com/lucidrains/lion-pytorch/blob/e9fbcfa59d126097433838e255e1468b55567658/lion_pytorch/triton.py
- https://github.com/lucidrains/lion-pytorch/blob/e9fbcfa59d126097433838e255e1468b55567658/lion_pytorch/foreach.py
- https://github.com/lucidrains/lion-pytorch/blob/e9fbcfa59d126097433838e255e1468b55567658/lion_pytorch/cautious_lion.py
- https://github.com/lucidrains/lion-pytorch/blob/e9fbcfa59d126097433838e255e1468b55567658/README.md
