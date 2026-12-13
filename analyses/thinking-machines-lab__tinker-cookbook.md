# thinking-machines-lab/tinker-cookbook

- URL: https://github.com/thinking-machines-lab/tinker-cookbook
- commit: `17b46ad987955559cee37195b0ee09f90897e4a0`
- relevance: partial

## Overview

SFT/RL recipes on top of Tinker (a remote LoRA training API). Client-side asynchronous pipelining (forward_backward and optim_step on the same clock), minibatch streaming to overlap sampling and training, policy-lag limits, and a LoRA learning-rate transfer table between models.

## Techniques

### async-dispatch-no-sync — split the batch into num_substeps and queue the next forward_backward before waiting for the previous result, keeping the remote GPU pipeline full

- Category `async-pipelining`, Bottleneck gpu-idle, latency-bound
- Evidence: [tinker_cookbook/rl/train.py · train_step](https://github.com/thinking-machines-lab/tinker-cookbook/blob/17b46ad987955559cee37195b0ee09f90897e4a0/tinker_cookbook/rl/train.py)

```
Pipelines ``forward_backward`` and ``optim_step`` so they land on the same
clock cycle, maximizing GPU utilization.
```
- Use in training: when using a remote asynchronous training API, queue requests in advance.

### streaming-minibatch-rl-train — run forward_backward as soon as a minibatch's worth of trajectories has gathered: overlap sampling and training within one iteration without waiting for the whole batch

- Category `training-loop`, Bottleneck gpu-idle, tail-latency
- Evidence: [tinker_cookbook/rl/train.py · StreamMinibatchConfig](https://github.com/thinking-machines-lab/tinker-cookbook/blob/17b46ad987955559cee37195b0ee09f90897e4a0/tinker_cookbook/rl/train.py)
- Use in training: remove trainer idle time in LLM RL with long rollout-length tails.

### async-rollout-off-policy — sample and train at the same time with sampling_steps_ahead (maximum policy lag), with the lag recorded as async/staleness_*

- Category `training-loop`, Bottleneck gpu-idle
- Evidence: [tinker_cookbook/rl/train.py · AsyncConfig.sampling_steps_ahead](https://github.com/thinking-machines-lab/tinker-cookbook/blob/17b46ad987955559cee37195b0ee09f90897e4a0/tinker_cookbook/rl/train.py)
- Pitfalls: for lagged data, record and monitor the KL (sample vs train) separately
- Use in training: secure throughput by allowing 1 to a few steps of off-policy.

### lora-lr-scaling-rule — the optimal LoRA LR ≈ 10x that of full fine-tuning (fitted value 9.8), and transfer between models by the ratio in the calibration table (transfer_lr)

- Category `hyperparameter-optimization`, Bottleneck developer-time, sample-efficiency
- Evidence: [tinker_cookbook/hyperparam_utils.py · get_lora_lr_multiplier / transfer_lr](https://github.com/thinking-machines-lab/tinker-cookbook/blob/17b46ad987955559cee37195b0ee09f90897e4a0/tinker_cookbook/hyperparam_utils.py)
- Evidence: [https://thinkingmachines.ai/blog/lora/ · LoRA Without Regret](https://thinkingmachines.ai/blog/lora/)
- Effect: for RL, even a rank-1 LoRA matches full fine-tuning; LoRA FLOPs ≈ 2/3 of full (Llama-3.1-8B, etc.)
- Pitfalls: LoRA on attention only is worse than on MLP only: apply to all layers
- Pitfalls: the LoRA gap grows at large batch
- Use in training: cut LR sweeps and use a very low rank for RL fine-tuning.

