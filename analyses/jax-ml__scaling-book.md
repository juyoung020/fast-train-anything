# jax-ml/scaling-book — "How to Scale Your Model" (deciding parallelism by roofline)

## Overview
The source of the LLM scaling textbook written by DeepMind authors. Chapters: roofline, tpus, gpus, sharding, transformers, training, applied-training, inference, applied-inference, profiling, jax-stuff. It turns every decision into an inequality of "arithmetic intensity vs hardware threshold".

## Key quantitative rules (original takeaways)
| Rule | Value | Chapter |
|---|---|---|
| bf16 matmul compute-bound condition | token batch > 240 (TPU v5e), ≈280 (H100) | roofline, inference |
| int8 weights + bf16 compute | batch > 120 | roofline |
| Max parameters with Adam + pure DP | HBM/10 | training |
| DP and ZeRO compute limit | ≈2500 tokens per GPU (H100/B200) | gpus |
| TP communication limit | Y > F/2475 → TP only within a node | gpus |
| Optimal FSDP size | X_opt = sqrt(B/F · M_X/M_Y · N) | training |
| In-node AllGather | ≈ B/450e9 (H100), measured NVLink ≈370GB/s | gpus |
| SHARP | 2x in theory, ≈30% measured | gpus |
| Attention in the generation phase | Low and constant intensity → always memory-bound | inference |
| Block remat | Save only layer inputs, 1 checkpoint per layer | transformers |

## Techniques
- **roofline-analysis**: Intensity(matmul) = BDF/(BD+DF+BF) → ≈B when B ≪ D, F.
- **comm-roofline-parallelism-choice**: AllGather time is independent of the number of devices: array size / bandwidth.
- **zero-redundancy-optimizer**, **selective-activation-recompute**, **prefill-decode-disaggregation**.

## Anti-patterns
Counting the batch in sequences makes the threshold judgment wrong (use token count).

## Use in training
Classify the cause of "GPU idle" in RL training by roofline first: if the policy-update minibatch (number of states) is below the critical batch (≈hundreds), tensor cores are fundamentally idle, and the fixes are enlarging the minibatch, bundling several updates, and a small-MLP megakernel. For multiple GPUs, see the DP limit with the 2500-tokens-per-GPU batch rule.

## Sources
- https://github.com/jax-ml/scaling-book/blob/173fb0851d7e654872f0327aff2e17607cf24106/roofline.md
- https://github.com/jax-ml/scaling-book/blob/173fb0851d7e654872f0327aff2e17607cf24106/inference.md
- https://github.com/jax-ml/scaling-book/blob/173fb0851d7e654872f0327aff2e17607cf24106/gpus.md
- https://github.com/jax-ml/scaling-book/blob/173fb0851d7e654872f0327aff2e17607cf24106/training.md
- https://github.com/jax-ml/scaling-book/blob/173fb0851d7e654872f0327aff2e17607cf24106/sharding.md
- https://github.com/jax-ml/scaling-book/blob/173fb0851d7e654872f0327aff2e17607cf24106/transformers.md
