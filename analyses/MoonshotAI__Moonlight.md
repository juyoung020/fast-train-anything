# MoonshotAI/Moonlight

## Overview
The "Muon is Scalable for LLM Training" report (Moonlight.pdf) and example code (examples/toy_train.py). Presents the two things needed to scale Muon to 3B-active/16B MoE and 5.7T tokens: (1) adding weight decay, (2) a correction that matches the update RMS per matrix shape to AdamW. The distributed implementation is Megatron-LM PR 1428.

## Speed claims
| Claim | Condition | Source |
|---|---|---|
| About 52% of the training FLOPs of AdamW (about 2x efficiency) | Scaling law, compute-optimal | README.md |

## Techniques
### 1. Matching the update RMS (update-rms-shape-scaling)
```python
A, B = param_shape[:2]
adjusted_ratio = 0.2 * math.sqrt(max(A, B))   # orthogonal-matrix RMS=1/sqrt(max) → scaled to 0.2
adjusted_lr = lr * adjusted_ratio
```
- Effect: matching AdamW's update RMS (empirically 0.2~0.4) lets AdamW's lr and wd be reused. Matrix and non-matrix parameters share one lr.
- Pitfall: the lr unit differs from the KellerJordan version's correction (max(1,A/B)^0.5). Do not mix them.

### 2. Decoupled weight decay (decoupled-weight-decay-matrix-optimizer)
`p.mul_(1 - lr*wd)` before the update. Report: prevents weight RMS growth over long training, which is the key to scalability.

### 3. Hybrid group / NS5 + torch.compile
Muon/AdamW separated by ndim and name (embed_tokens, lm_head). @torch.compile on the NS function.

## Verification and measurement
No code tests. The report has scaling-law curves and benchmark tables such as MMLU.

## Anti-patterns
- The toy example logs `loss.item()` every step: host synchronization (violates no-host-sync). It is an example, so remove it in real use.

## Sources
- https://github.com/MoonshotAI/Moonlight/blob/c2ad5b20c605086526a179d36901bfc41b52b44b/examples/toy_train.py
- https://github.com/MoonshotAI/Moonlight/blob/c2ad5b20c605086526a179d36901bfc41b52b44b/README.md
- https://github.com/NVIDIA/Megatron-LM/pull/1428
