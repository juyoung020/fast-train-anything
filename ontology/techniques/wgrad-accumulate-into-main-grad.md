# Fused gradient accumulation: wgrad GEMM accumulates directly into the FP32 main_grad buffer (beta=1), no separate grad tensor or add kernel (`wgrad-accumulate-into-main-grad`)

- Category: `kernel-fusion`
- Bottleneck: `memory-capacity`, `memory-roundtrip`
- Repositories: 1

Also known as: Fused gradient accumulation - the wgrad GEMM accumulates directly into the FP32 main_grad buffer (beta=1), with no separate grad tensor or add kernel

## Cases

### [NVIDIA/Megatron-LM](../../analyses/NVIDIA__Megatron-LM.md)

- Evidence: [megatron/core/tensor_parallel/layers.py · fused_weight_gradient_mlp_cuda.wgrad_gemm_accum_fp32 / wgrad_gemm_accum_fp16](https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/tensor_parallel/layers.py)
- Use in training: For training with many microbatch accumulations, do BF16 parameters + FP32 gradient accumulation in the GEMM epilogue.
- Pitfalls: Returns None to autograd via the grad_added_to_main_grad flag - mixing with the framework's default grad path double-accumulates.

```
if weight.main_grad.dtype == torch.float32:
    fused_weight_gradient_mlp_cuda.wgrad_gemm_accum_fp32(total_input, grad_output, weight.main_grad)
```

