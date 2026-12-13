# On weight sync, flush the generation engine's prefix cache and wait overlapped with the transfer (`prefix-cache-reset-on-weight-sync`)

- Category: `kv-cache`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: On weight sync, clear the generation engine's prefix cache and wait overlapped with transfer

## Cases

### [OpenRLHF/OpenRLHF](../../analyses/OpenRLHF__OpenRLHF.md)

- Evidence: [openrlhf/trainer/ray/ppo_actor.py · broadcast_to_vllm](https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/trainer/ray/ppo_actor.py)
- Use in training: Reuse GRPO group prompts via the prefix cache while keeping policy-update consistency
- Pitfalls: If not cleared, generation uses the previous policy's KV -> silent off-policy

```
for engine in self.vllm_engines:
    cache_reset_refs.append(engine.reset_prefix_cache.remote())
torch.cuda.empty_cache()
self._weight_transfer.send_weights()
if cache_reset_refs:
    ray.get(cache_reset_refs)
```

