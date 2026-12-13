# MoonshotAI/checkpoint-engine — RL weight update in 20 seconds

## Overview
Weight-update middleware from training engine → inference engine (vLLM). The ParameterServer lives on the same node as the inference engine. Two paths: Broadcast (synchronous full update, default) and P2P (for joining new instances, Mooncake transfer engine).

## Speed claims (README table, vLLM v0.10.2rc1)
| Model | Device | Meta | Broadcast | P2P |
|---|---|---|---|---|
| GLM-4.5-Air BF16 | 8xH800 TP8 | 0.12s | 3.47s | 4.12s |
| Qwen3-235B BF16 | 8xH800 TP8 | 0.33s | 6.22s | 7.10s |
| Kimi-K2 FP8 | 256xH20 TP16 | 1.22s | 16.04s | 16.75s |

## Techniques
- **3-stage pipeline**: H2D (disk/training engine → GPU) → broadcast (between workers) → reload (the engine copies only the parts it needs). The shared buffer is a `bucket_size*2` double buffer, the handle is passed to the engine once via CUDA IPC, and control goes over ZeroMQ.
- **Automatic bucket size**: if the largest tensor ≤ free memory/3, use the h2d buffer (H2D on all ranks in parallel), otherwise fall back to serial.
- **Early exit on failure**: ret_code all_reduce per bucket.
- **P2P bucket assignment**: assigned so each sender/receiver pair fills the bandwidth.

## Use in training
In colocated RL it reduces the bubble between the end of the training phase and the start of the rollout. The larger the model, the bigger the effect.

## Anti-patterns
- synchronize+all_reduce per bucket: when buckets are small, the synchronization cost dominates.

## Sources
- https://github.com/MoonshotAI/checkpoint-engine/blob/0ac607299eb711cdd6b164e9eba04a7ade9cf98b/checkpoint_engine/ps.py
- https://github.com/MoonshotAI/checkpoint-engine/blob/0ac607299eb711cdd6b164e9eba04a7ade9cf98b/README.md
- https://arxiv.org/abs/2507.20534
