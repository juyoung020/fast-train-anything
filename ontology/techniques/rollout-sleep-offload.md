# In colocated mode, sleep the rollout engine during training and wake it for generation; transfer weights trainer->inference via a model update group (`rollout-sleep-offload`)

- Category: `memory-saving`
- Bottleneck: `gpu-idle`, `kv-cache-memory`, `memory-capacity`
- Repositories: 4

Also known as: Alternating offload of training/rollout engines in colocated placement / In colocated mode, sleep the rollout engine during training and wake it for generation; transfer training->inference weights via a model-update group / Put the generation engine (vLLM) weights and KV cache to sleep on CPU during training, wake just before generation / Put the training engine and generation engine on the same GPU and alternate by moving one side's state to CPU at each phase

## Cases

### [OpenRLHF/OpenRLHF](../../analyses/OpenRLHF__OpenRLHF.md)

- Evidence: [openrlhf/trainer/ray/ppo_actor.py · PolicyModelActor.offload_states / reload_states](https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/trainer/ray/ppo_actor.py), [README.md · --train.colocate_all --vllm.enable_sleep --ds.enable_sleep](https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/README.md)
- Use in training: Splitting GPUs into training and generation leaves one side idle, so share the same GPU and use it alternately
- Pitfalls: Each switch needs torch.cuda.empty_cache and a barrier - for small models the offload round-trip eats the gain

```
# initial offload
if strategy.args.ds.enable_sleep:
    offload_deepspeed_states(self.actor.model)
def reload_states(self):
    reload_deepspeed_states(self.actor.model)
```

### [alibaba/ChatLearn](../../analyses/alibaba__ChatLearn.md)

- Evidence: [README.md · colocation](https://github.com/alibaba/ChatLearn/blob/b7af31a972eb6c420ef0b5c04ea920820d68f784/README.md)
- Use in training: Alternate policy training and generation on the same GPUs.

### [alibaba/ROLL](../../analyses/alibaba__ROLL.md)

- Evidence: [roll/distributed/executor/model_update_group.py · ModelUpdateGroup.model_update](https://github.com/alibaba/ROLL/blob/344f0838734a18def8f60a27e4b965b63cca9afe/roll/distributed/executor/model_update_group.py), [roll/distributed/strategy/vllm_strategy.py · vLLM offload/load](https://github.com/alibaba/ROLL/blob/344f0838734a18def8f60a27e4b965b63cca9afe/roll/distributed/strategy/vllm_strategy.py)
- Use in training: Training and generation alternate on the same GPUs.

### [huggingface/trl](../../analyses/huggingface__trl.md)

- Evidence: [docs/source/reducing_memory_usage.md · vLLM sleep mode](https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/docs/source/reducing_memory_usage.md), [trl/trainer/grpo_trainer.py · enable_sleep_mode=args.vllm_enable_sleep_mode](https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/trl/trainer/grpo_trainer.py)
- Use in training: Frees training memory when alternating generation and training on the same GPU (colocate)
- Pitfalls: Host-to-device transfer latency on wake

