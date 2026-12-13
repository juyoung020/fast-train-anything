# In backward hooks, copy each parameter gradient D2H non_blocking to pinned memory on a side stream + record an event (`cpu-offload-optimizer`)

- Category: `memory-saving`
- Bottleneck: `gpu-idle`, `memory-capacity`, `optimizer-state-memory`, `pcie-transfer`
- Repositories: 4

Also known as: In the backward hook, copy each parameter's gradient to pinned memory on a side stream with non_blocking D2H + event recording, and the step updates on the CPU in ready order and then H2D / Keep FP32 master and Adam state in pinned CPU memory (or NVMe), update with CPU Adam, and copy only the BF16 copy to GPU / Move optimizer state and step to CPU (gradients optionally too) / Offload only a 0-1 fraction of optimizer state to CPU (HybridDeviceOptimizer)

## Cases

### [alibaba/Pai-Megatron-Patch](../../analyses/alibaba__Pai-Megatron-Patch.md)

- Evidence: [examples/deepseek_v3/README.md · OPTIMIZER_OFFLOAD=${20} # false, 或输入0～1的小数作为参数offload比例](https://github.com/alibaba/Pai-Megatron-Patch/blob/a098ca5acbdeaf7172ce0393fa309b39a77506db/examples/deepseek_v3/README.md), [megatron_patch/fixes/optimizer_offloading/README.md · modified DistributedOptimizer._copy_model_params_to_main_params](https://github.com/alibaba/Pai-Megatron-Patch/blob/a098ca5acbdeaf7172ce0393fa309b39a77506db/megatron_patch/fixes/optimizer_offloading/README.md)
- Use in training: When GPU memory is slightly short, offload only the needed fraction instead of everything to minimize CPU step time.
- Pitfalls: Megatron-LM-250328 offload path does not converge without the patch (README warning: '请务必执行如下链接的修复，否则会出现不收敛')

### [deepspeedai/DeepSpeed](../../analyses/deepspeedai__DeepSpeed.md)

- Evidence: [deepspeed/runtime/zero/stage_1_and_2.py · cpu_offload / cpu_offload_pin_memory](https://github.com/deepspeedai/DeepSpeed/blob/6f3c014ccf6c627cd5df7e959a13aeaccbc5e833/deepspeed/runtime/zero/stage_1_and_2.py), [csrc/includes/cpu_adam.h · set_params_copy (writes bf16 copy simultaneously)](https://github.com/deepspeedai/DeepSpeed/blob/6f3c014ccf6c627cd5df7e959a13aeaccbc5e833/csrc/includes/cpu_adam.h)
- Use in training: Last resort when a large model must train within one GPU's memory.
- Pitfalls: PCIe bandwidth is the ceiling; gains require larger batch/accumulation steps to lower update frequency.

### [meta-pytorch/torchtune](../../analyses/meta-pytorch__torchtune.md)

- Evidence: [docs/source/tutorials/memory_optimizations.rst · Offloading Optimizer/Gradient states to CPU (torchao CPUOffloadOptimizer)](https://github.com/meta-pytorch/torchtune/blob/adf8db3311f433ad0cf1cd4cf2792e9aa284ea52/docs/source/tutorials/memory_optimizations.rst)
- Use in training: In single-GPU full fine-tuning, move optimizer state to RAM
- Pitfalls: CPU optimizer step becomes the bottleneck -> amortize by using all-bf16 and raising GPU work per step with larger batches/accumulation
- Pitfalls: Paged 8-bit saves a lot of memory and torchao AdamW8bit is faster (docs comparison)

### [pytorch/ao](../../analyses/pytorch__ao.md)

- Evidence: [torchao/optim/cpu_offload.py · CPUOffloadOptimizer](https://github.com/pytorch/ao/blob/1557759094a9967f491a1e9df9fe8d31dfe30b94/torchao/optim/cpu_offload.py)
- Effect: claim: ViT giant 1.1B memory 9.82GB -> 5.24GB, step 1.27s -> 1.52s (DeepSpeed ZeRO-Offload 3.13s); source: torchao/optim/README.md; conditions: 4070Ti SUPER 16GB
- Use in training: When training a large model on a consumer GPU (16GB), overlap backward with D2H copies and move the optimizer to the CPU without GPU idle
- Pitfalls: CPU RAM needs 2x the model plus the optimizer state extra
- Pitfalls: If a gradient for the same parameter arrives twice, it is re-queued to the end to keep order

```
self.stream.wait_stream(getattr(torch, self.device).current_stream())
p_host.grad.copy_(p_device.grad, non_blocking=True)
self.queue[p_device] = self.stream.record_event()
p_host = torch.empty_like(p_device, device="cpu", pin_memory=True)
```

