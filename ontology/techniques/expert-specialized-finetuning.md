# Collect expert routing stats (gate/token scores) on task samples, train only cumulative top_p experts (`expert-specialized-finetuning`)

- Category: `memory-saving`
- Bottleneck: `memory-capacity`, `optimizer-state-memory`
- Repositories: 1

Also known as: Collect expert selection stats (gate/token scores) on task samples, make only cumulative top_p experts trainable, and convert the rest to register_buffer so grads and optimizer state never exist

## Cases

### [deepseek-ai/ESFT](../../analyses/deepseek-ai__ESFT.md)

- Evidence: [esft.py · to_buffer / to_param / to_esft](https://github.com/deepseek-ai/ESFT/blob/3746ca74410c92163cc521571dbd17579bfdc962/esft.py), [scripts/expert/generate_expert_config.py · get_summary](https://github.com/deepseek-ai/ESFT/blob/3746ca74410c92163cc521571dbd17579bfdc962/scripts/expert/generate_expert_config.py)
- Use in training: When fine-tuning large MoE policies/models, train only relevant experts; converting to buffers guarantees no optimizer state, more reliably than requires_grad=False.
- Pitfalls: DDP errors when there are no trainable parameters; add a dummy parameter.
- Pitfalls: Under EP, force requires_grad_ on the input of the lowest trainable layer so every rank runs the same number of all2all backward passes (train_ep.py).

```
for expert_id in range(len(layer.mlp.experts)):
    if expert_id in trainable_experts:
        to_param(layer.mlp.experts[expert_id])
    else:
        to_buffer(layer.mlp.experts[expert_id])
```

