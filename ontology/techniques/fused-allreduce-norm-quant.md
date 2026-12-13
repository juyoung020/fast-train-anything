# all-reduce + residual add + RMSNorm + FP8/FP4 quantization in one kernel (`fused-allreduce-norm-quant`)

- Category: `kernel-fusion`
- Bottleneck: `launch-overhead`, `memory-roundtrip`
- Repositories: 1

Also known as: All-reduce + residual add + RMSNorm + FP8/FP4 quantization in one kernel

## Cases

### [NVIDIA/TensorRT-LLM](../../analyses/NVIDIA__TensorRT-LLM.md)

- Evidence: [cpp/tensorrt_llm/kernels/communicationKernels/allReduceFusionKernels.cu · HasRMSNorm<Pattern>, allreduce_fusion_kernel_twoshot_sync](https://github.com/NVIDIA/TensorRT-LLM/blob/3429d018f7e6bd4f2c0935984b2e85dc238a7133/cpp/tensorrt_llm/kernels/communicationKernels/allReduceFusionKernels.cu)
- Use in training: In tensor-parallel training/inference, attach the elementwise ops right after communication to the communication kernel epilogue to eliminate memory round-trips
- Pitfalls: If the token count is at most kOneShotMaxToken use one-shot, otherwise two-shot, so the path splits

