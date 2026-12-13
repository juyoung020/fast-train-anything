# Dequantize 4-bit weights into one global per-device buffer, overwritten each time (`dequant-scratch-buffer-reuse`)

- Category: `memory-saving`
- Bottleneck: `launch-overhead`, `memory-capacity`
- Repositories: 1

Also known as: Overwrite 4-bit weight dequantization into one global buffer per device

## Cases

### [unslothai/unsloth](../../analyses/unslothai__unsloth.md)

- Evidence: [unsloth/kernels/utils.py · fast_dequantize (WEIGHT_BUFFERS)](https://github.com/unslothai/unsloth/blob/33241dcae03a0f75b42e5e8887ac6fb4c4b57653/unsloth/kernels/utils.py)
- Use in training: In QLoRA, reuse one max-size buffer instead of newly allocating a bf16 weight tensor per layer
- Pitfalls: Default-stream only; using the global buffer on other streams or during compilation causes a race condition

```
if WEIGHT_BUFFER is None or WEIGHT_BUFFER.dtype != dtype:
    WEIGHT_BUFFERS[device_index] = WEIGHT_BUFFER = torch_empty(size, ...)
if size > WEIGHT_BUFFER.numel():
    WEIGHT_BUFFER.resize_(size)
out = WEIGHT_BUFFER[:size].view(shape)
```

