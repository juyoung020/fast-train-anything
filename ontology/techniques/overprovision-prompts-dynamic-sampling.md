# For dynamic sampling (drop all-correct/all-wrong groups), launch extra prompts up to max_additional_running_prompts in advance (`overprovision-prompts-dynamic-sampling`)

- Category: `scheduling-batching`
- Bottleneck: `gpu-idle`, `sample-efficiency`
- Repositories: 1

Also known as: Anticipating dynamic sampling (discarding all-correct/all-wrong groups), launch extra prompts up to a cap (max_additional_running_prompts) and abort remaining requests once the batch is full

## Cases

### [alibaba/ROLL](../../analyses/alibaba__ROLL.md)

- Evidence: [roll/distributed/scheduler/generate_scheduler.py · ReplayBuffer._check_send_new_request / abort / gc](https://github.com/alibaba/ROLL/blob/344f0838734a18def8f60a27e4b965b63cca9afe/roll/distributed/scheduler/generate_scheduler.py)
- Use in training: Removes the round trip of regenerating batches due to filtered groups (cuts DAPO dynamic-sampling cost).
- Pitfalls: gc removes a group only after all its prompts are cleanly aborted; violating the order loses responses

```
elif self.is_use_additional_prompts and self.batch_size > 0 and (
    self.running_prompts + self.running_extra_prompts < self.max_additional_running_prompts):
    return True
```

