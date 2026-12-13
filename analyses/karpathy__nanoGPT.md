# karpathy/nanoGPT — minimal GPT training loop

## Overview
train.py ~300 lines, model.py ~300 lines. The prototype of a single-GPU training speedup checklist.

## Speed claims
| Claim | Source |
|---|---|
| ~250 → 135 ms/iter with torch.compile | README.md |

## Techniques
1. `torch.compile(model)`.
2. bf16 autocast (GradScaler only for fp16), TF32 allowed.
3. `F.scaled_dot_product_attention(is_causal=True)` flash attention.
4. fused AdamW.
5. **Data**: prepare.py produces a uint16 .bin → `get_batch` does random memmap slices + `pin_memory().to(non_blocking=True)`, and prefetches the next batch right after issuing forward (removes GPU idle, no worker process needed).
6. Turn off `require_backward_grad_sync` during DDP accumulation.
7. `zero_grad(set_to_none=True)`, `estimate_mfu`.

## Use in training
A basic configuration template for RL and small-model training. In particular, "preprocess in advance, and during training do slices + asynchronous copies".

## Sources
- https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py
- https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py
- https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/README.md
