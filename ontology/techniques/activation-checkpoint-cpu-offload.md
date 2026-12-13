# Store checkpointed layer inputs to CPU non_blocking, bring back for recomputation in backward (unsloth style) (`activation-checkpoint-cpu-offload`)

- Category: `memory-saving`
- Bottleneck: `activation-memory`, `memory-capacity`
- Repositories: 3

Also known as: Choose activation checkpointing mode sel/full/offload and number of layers it applies to (MP_AC_LAYERS) / Offload gradient-checkpoint boundary activations to the CPU asynchronously and bring them back at backward / Store checkpointed layer inputs on CPU with non_blocking and bring them back for recomputation in backward (unsloth style)

## Cases

### [alibaba/Pai-Megatron-Patch](../../analyses/alibaba__Pai-Megatron-Patch.md)

- Evidence: [examples/qwen3/README.md · AC=${19} # 激活检查点模式: sel, full, offload, false](https://github.com/alibaba/Pai-Megatron-Patch/blob/a098ca5acbdeaf7172ce0393fa309b39a77506db/examples/qwen3/README.md)
- Use in training: Selective recomputation by default; if short, full or CPU offload for only some layers.

### [hiyouga/LlamaFactory](../../analyses/hiyouga__LlamaFactory.md)

- Evidence: [src/llamafactory/model/model_utils/checkpointing.py · get_unsloth_gradient_checkpointing_func (UnslothGradientCheckpointing)](https://github.com/hiyouga/LlamaFactory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/model/model_utils/checkpointing.py)
- Use in training: Keep only layer inputs on CPU so checkpoint memory is independent of layer count
- Pitfalls: Uses only non_blocking without a separate stream or pinned memory, so actual overlap is limited (inferred)

```
saved_hidden_states = hidden_states.to("cpu", non_blocking=True)
with torch.no_grad():
    outputs = forward_function(hidden_states, *args)
...
hidden_states = hidden_states.to("cuda", non_blocking=True).detach()
```

### [unslothai/unsloth](../../analyses/unslothai__unsloth.md)

- Evidence: [unsloth/models/_utils.py · Unsloth_Offloaded_Gradient_Checkpointer (imported from unsloth_zoo.gradient_checkpointing)](https://github.com/unslothai/unsloth/blob/33241dcae03a0f75b42e5e8887ac6fb4c4b57653/unsloth/models/_utils.py)
- Use in training: In long-context LoRA, keep only layer inputs on the CPU so GPU activation memory is independent of layer count
- Pitfalls: The real implementation is in the separate repo unsloth_zoo (this repo only re-exports)

