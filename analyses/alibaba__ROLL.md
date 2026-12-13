# alibaba/ROLL — asynchronous, tail-aware LLM RL

## Overview
Ray multi-role (actor_train, actor_infer, reference, reward, critic) + Megatron-Core/FSDP2 + vLLM/SGLang. RLVR, agentic, distill and DPO pipelines. Speed-related papers: ROLL Flash (arXiv 2510.11345), RollPacker (2509.21009), RollArt (2512.22560, OSDI26).

## Speed claims
| Item | Value |
|---|---|
| ROLL Flash | RLVR up to 2.24x, agentic 2.72x (versus synchronous) |
| RollPacker | 2.03~2.56x over veRL, up to 128 H800 |

## Techniques
- **Transactional ReplayBuffer** (`roll/distributed/scheduler/generate_scheduler.py`): poll (rate limit) → begin (step binding) → commit/abort → gc (epoch-style reclamation). Allowed lag with `async_generation_ratio` (fractions possible). 0 means synchronous.
- **Extra prompts issued ahead**: the share that dynamic sampling will filter out is launched in advance, and aborted once the batch fills.
- **tail batching** (paper): long responses go in a separate long round.
- **sleep/offload + model update group**.

## Use in training
In GRPO/DAPO-style training, the time the training GPUs idle because of the rollout tail is reduced with 1-step-lag asynchrony or tail batching.

## Sources
- https://github.com/alibaba/ROLL/blob/344f0838734a18def8f60a27e4b965b63cca9afe/roll/distributed/scheduler/generate_scheduler.py
- https://arxiv.org/abs/2510.11345 , https://arxiv.org/abs/2509.21009 , https://arxiv.org/abs/2506.06122
