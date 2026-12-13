# Run forward_backward as soon as a minibatch of trajectories arrives, overlapping sampling and training in one iteration without waiting for the full batch (`streaming-minibatch-rl-train`)

- Category: `training-loop`
- Bottleneck: `gpu-idle`, `tail-latency`
- Repositories: 1

Also known as: Run forward_backward immediately once trajectories fill a minibatch - overlapping sampling and training within one iteration without waiting for the whole batch

## Cases

### [thinking-machines-lab/tinker-cookbook](../../analyses/thinking-machines-lab__tinker-cookbook.md)

- Evidence: [tinker_cookbook/rl/train.py · StreamMinibatchConfig](https://github.com/thinking-machines-lab/tinker-cookbook/blob/17b46ad987955559cee37195b0ee09f90897e4a0/tinker_cookbook/rl/train.py)
- Use in training: Remove learner idle time in LLM RL with long rollout-length tails.

