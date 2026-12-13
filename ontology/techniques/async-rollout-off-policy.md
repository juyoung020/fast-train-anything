# Sample and train concurrently with sampling_steps_ahead (max policy lag), lag logged as async/staleness_* (`async-rollout-off-policy`)

- Category: `async-pipelining`
- Bottleneck: `gpu-idle`, `straggler`, `tail-latency`
- Repositories: 6

Also known as: Concurrent generation and training on separate GPUs, version lag capped by max_head_offpolicyness / Per-node CPU producer actors request SGLang and feed a global batch collector, with backpressure from a completion-prefetch cap / Run rollout generation concurrently with training in a separate process/queue, recording policy version / Run sampling and training concurrently with sampling_steps_ahead (max policy lag), recording lag via async/staleness_* / Separate generation actors and training actors with a Ray queue and bound maximum staleness with rollout slot tokens / Set allowed policy lag (steps, fractional allowed) with async_generation_ratio and overlap rollout and training

## Cases

### [OpenRLHF/OpenRLHF](../../analyses/OpenRLHF__OpenRLHF.md)

- Evidence: [openrlhf/trainer/ppo_trainer_async.py · GenerateSamplesActor.fit / TrainingActor.fit (rollout_slots, async_queue_size)](https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/trainer/ppo_trainer_async.py)
- Use in training: Run generation and training concurrently so the training GPU does not idle during the 80% generation interval
- Pitfalls: If filtering leaves 0 samples, the slot token must be returned to avoid deadlock
- Pitfalls: async_queue_size is the upper bound on policy staleness (degree of off-policy)

```
global_step = self.rollout_slots.get(block=True)
...
# Nothing enqueued => trainer will never "consume" this slot,
# so we must return the token here (prevents token leak / deadlock).
self.rollout_slots.put(global_step, block=True)
```

### [THUDM/slime](../../analyses/THUDM__slime.md)

- Evidence: [docs/en/advanced/rollout-scheduling.md · From a warm local queue to distributed producers (straw, DistributedRollout)](https://github.com/THUDM/slime/blob/8ec3d9edd9d19ac08e989770dad502f9e3d4db89/docs/en/advanced/rollout-scheduling.md)
- Use in training: Fast producers fill the next batch without barriers so the training GPU does not wait on the generation tail
- Pitfalls: At the weight-publish moment it still stops admission and coordinates in-flight work - not all synchronization disappears
- Pitfalls: Aborted groups are returned to the buffer, not as completed data

### [alibaba/ROLL](../../analyses/alibaba__ROLL.md)

- Evidence: [roll/distributed/scheduler/generate_scheduler.py · ReplayBuffer.get_batch / advance_step](https://github.com/alibaba/ROLL/blob/344f0838734a18def8f60a27e4b965b63cca9afe/roll/distributed/scheduler/generate_scheduler.py)
- Effect: claim: RLVR up to 2.24x, agentic 2.72x; source: https://arxiv.org/abs/2510.11345; conditions: same GPU count, vs synchronous
- Use in training: Keeps training GPUs busy during rollout tail latency. Cap lag at 1 step or less to control policy mismatch.
- Pitfalls: Ratio 0 is synchronous training (special case); compare sync/async with the same code
- Pitfalls: From the oldest allowed step take only the fractional-part share, bounding the lag distribution

```
min_step = self.current_step - math.ceil(self.async_generation_ratio)
elif step == min_step:
    if self.async_generation_ratio % 1 == 0: expected = expected_samples - collected_samples
    else: expected = int(expected_samples * (self.async_generation_ratio % 1))
```

### [areal-project/AReaL](../../analyses/areal-project__AReaL.md)

- Evidence: [docs/en/algorithms/async.md · Off-Policyness Control (rollout.max_head_offpolicyness, mask_stale_tokens)](https://github.com/areal-project/AReaL/blob/792554ffe7a50fbcde5c66ab843eeb46737fffd2/docs/en/algorithms/async.md)
- Effect: claim: synchronous setting (0) usually 2x slower than async; source: docs/en/algorithms/async.md; conditions: docs statement
- Use in training: Keep training GPUs busy during long rollouts while bounding lag by a quantitative cap
- Pitfalls: Raising the cap increases throughput but lowers stability; typically 2-8
- Pitfalls: Stale-token masking excludes only loss targets; normalization denominator, rewards, and advantages are kept

```
rollout:
  max_head_offpolicyness: 4  # Allow up to 4 version steps behind
  mask_stale_tokens: true
```

### [huggingface/trl](../../analyses/huggingface__trl.md)

- Evidence: [trl/trainer/async_grpo_trainer.py · RolloutGroup.model_version / _child_main(samples_queue)](https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/trl/trainer/async_grpo_trainer.py)
- Use in training: Hide GPU idle time from long rollout tails by overlapping generation and training
- Pitfalls: Rollouts may lag a few versions, requiring importance correction

### [thinking-machines-lab/tinker-cookbook](../../analyses/thinking-machines-lab__tinker-cookbook.md)

- Evidence: [tinker_cookbook/rl/train.py · AsyncConfig.sampling_steps_ahead](https://github.com/thinking-machines-lab/tinker-cookbook/blob/17b46ad987955559cee37195b0ee09f90897e4a0/tinker_cookbook/rl/train.py)
- Use in training: Secure throughput by allowing 1 to a few steps of off-policy.
- Pitfalls: Record and monitor KL (sample vs train) separately for stale data

