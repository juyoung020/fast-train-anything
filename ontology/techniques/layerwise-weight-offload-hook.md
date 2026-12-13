# AlignDevicesHook: load weights from weights_map (CPU/disk) to the execution device just before module forward, back to meta right after (`layerwise-weight-offload-hook`)

- Category: `memory-saving`
- Bottleneck: `memory-capacity`, `pcie-transfer`
- Repositories: 1

Also known as: AlignDevicesHook loads weights from weights_map (CPU/disk) to the execution device right before module forward and returns them to meta right after, so only one module's weights reside on GPU

## Cases

### [huggingface/accelerate](../../analyses/huggingface__accelerate.md)

- Evidence: [src/accelerate/hooks.py · AlignDevicesHook.pre_forward / post_forward](https://github.com/huggingface/accelerate/blob/bcc1fe6c8a53945effd3987caf6ee2069148ae84/src/accelerate/hooks.py)
- Use in training: Running eval/reward model inference with models that do not fit in GPU (unsuitable for training loop hot paths)
- Pitfalls: Synchronous copies, no prefetch; throughput bound by PCIe bandwidth, so for inference/eval rather than training
- Pitfalls: Tied weights must be tracked separately to avoid duplicate loading

```
A generic `ModelHook` that ensures inputs and model weights are on the same device for the forward pass of the
associated module, potentially offloading the weights after the forward pass.
```

