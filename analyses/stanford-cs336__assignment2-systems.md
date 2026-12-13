# stanford-cs336/assignment2-systems — LM training systems assignment (FA2, DDP, FSDP, ZeRO)

## Overview
CS336 2026 assignment 2. The repository has an empty `cs336_systems`, the reference LM of assignment 1 (`cs336-basics`), a handout PDF and grading tests. What students implement: FlashAttention-2 (PyTorch tiled version + Triton version, forward and backward), DDP that overlaps backward and communication, FSDP (bf16 communication, fp32 master), and a sharded optimizer.

## Techniques (what the tests and interfaces define)
- **online-softmax-flash-tiling** + **recompute-in-backward**: the forward pass returns O and L=logsumexp, and the backward pass recomputes.
- **bucketed-grad-reduce-overlap**: per-parameter asynchronous communication as soon as the gradient is ready, wait before the step.
- **zero-redundancy-optimizer**: FSDP all-gather/reduce-scatter + a sharded optimizer.
- **bf16-autocast-no-scaler**: communication and compute in bf16 with compute_dtype.
- Document links: **no-host-sync**, **ddp-no-sync-grad-accumulation**, **pinned-host-staging** (evidence from the PyTorch tuning guide and HF documents, URL evidence).

## Verification
- Attention: rtol/atol 1e-2 on O, L and gradients versus the standard implementation, causal mask.
- DDP: compared with single-process training on fixed data.

## Use in training
Verify your own distributed and attention implementations with this test style (reference comparison + fixed fixtures). In multi-GPU RL training too, the baseline is the "single-GPU result = distributed result" comparison.

## Sources
- https://github.com/stanford-cs336/assignment2-systems/blob/ca8bc81a59b70516f7ebb2da4808daade877c736/tests/adapters.py
- https://github.com/stanford-cs336/assignment2-systems/blob/ca8bc81a59b70516f7ebb2da4808daade877c736/tests/test_attention.py
- https://github.com/stanford-cs336/assignment2-systems/blob/ca8bc81a59b70516f7ebb2da4808daade877c736/tests/test_ddp.py
- https://github.com/stanford-cs336/assignment2-systems/blob/ca8bc81a59b70516f7ebb2da4808daade877c736/README.md
