# Fill receive buffers with -0.0 and poll the data itself until values are no longer -0 (`lamport-flag-free-allreduce`)

- Category: `multi-device`
- Bottleneck: `communication`, `latency-bound`
- Repositories: 1

Also known as: Pre-fill the receive buffer with -0.0 and poll the data itself until a value is no longer -0 - one-shot all-reduce with no separate flags or barriers, cleaned by a rotating triple buffer

## Cases

### [NVIDIA/TensorRT-LLM](../../analyses/NVIDIA__TensorRT-LLM.md)

- Evidence: [cpp/tensorrt_llm/kernels/communicationKernels/allReduceFusionKernels.cu · LamportComm, allreduce_fusion_kernel_oneshot_lamport](https://github.com/NVIDIA/TensorRT-LLM/blob/3429d018f7e6bd4f2c0935984b2e85dc238a7133/cpp/tensorrt_llm/kernels/communicationKernels/allReduceFusionKernels.cu)
- Use in training: Finish small tensor-parallel all-reduces (few tokens) in one shot without round-trip synchronization to cut latency
- Pitfalls: Cannot be distinguished if the real result is -0.0 - the writer must write -0 as +0 (inferred: the implementation handles this)
- Pitfalls: Three buffers rotate - the one being written, the one others are reading, the one to clean

```
int data_offset = flag_value % 3;
int clear_offset = (flag_value + 2) % 3;
...
float4 clear_vec = get_neg_zero();
...
done &= !is_neg_zero(vals[r]);
```

