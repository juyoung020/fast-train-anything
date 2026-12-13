# Per-layer immediate update via register_post_accumulate_grad_hook (no gradient buffers) (`optimizer-step-in-backward`)

- Category: `memory-saving`
- Bottleneck: `memory-capacity`, `optimizer-state-memory`
- Repositories: 2

Also known as: Apply the optimizer step as soon as each parameter's gradient is ready and free the gradient buffer / Per-layer immediate update via register_post_accumulate_grad_hook (removes gradient buffers)

## Cases

### [jiaweizzhao/GaLore](../../analyses/jiaweizzhao__GaLore.md)

- Evidence: [README.md · Save weight gradient memory using per-layer weight updates](https://github.com/jiaweizzhao/GaLore/blob/2cc66f88cce189e505affbb91042a8e77f5bf4e9/README.md)
- Use in training: In single-GPU pretraining, never hold all gradients at once
- Pitfalls: Hard to combine with gradient accumulation and global gradient clipping

```
def optimizer_hook(p):
    optimizer_dict[p].step()
    optimizer_dict[p].zero_grad()
p.register_post_accumulate_grad_hook(optimizer_hook)
```

### [meta-pytorch/torchtune](../../analyses/meta-pytorch__torchtune.md)

- Evidence: [docs/source/tutorials/memory_optimizations.rst · Fusing Optimizer Step into Backward Pass (OptimizerInBackward)](https://github.com/meta-pytorch/torchtune/blob/adf8db3311f433ad0cf1cd4cf2792e9aa284ea52/docs/source/tutorials/memory_optimizations.rst)
- Use in training: In full fine-tuning, remove the peak of holding all gradients at once
- Pitfalls: Cannot be used with gradient accumulation (gradient_accumulation_steps=1)
- Pitfalls: Small effect when few parameters are trained, as with LoRA

