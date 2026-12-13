# Reuse a generated batch steps_per_generation x num_iterations times (less frequent generation) (`generation-reuse-steps-per-generation`)

- Category: `training-loop`
- Bottleneck: `gpu-idle`, `sample-efficiency`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Reuse a generation batch steps_per_generation×num_iterations times (lower generation frequency)

## Cases

### [huggingface/trl](../../analyses/huggingface__trl.md)

- Evidence: [trl/trainer/grpo_trainer.py · _prepare_inputs (generate_every, _buffered_inputs)](https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/trl/trainer/grpo_trainer.py)
- Use in training: Amortize generation cost by running multiple grad accumulations/epochs per expensive rollout
- Pitfalls: num_iterations>1 makes it off-policy, requiring old_per_token_logps and clipping

```
generate_every = self.args.steps_per_generation * self.num_iterations
if self._step % generate_every == 0 or self._buffered_inputs is None:
```

